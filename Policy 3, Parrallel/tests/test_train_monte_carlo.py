"""Tests for the repeated-solve Monte Carlo training driver."""

from types import SimpleNamespace

import pytest

from cg_controller import CGDualVector, CGIterationState
from monte_carlo_rl import MonteCarloAgent
from train_monte_carlo import linear_epsilon, train_monte_carlo
from training_checkpoint import load_training_checkpoint


class FakeModel:
    def __init__(self):
        self.disposed = False

    def dispose(self):
        self.disposed = True


class FakeSolver:
    instances = []

    def __init__(self, graph, *, controller, verbose, **options):
        self.graph = graph
        self.controller = controller
        self.epsilon = controller.agent.epsilon
        self.verbose = verbose
        self.options = options
        self.master = SimpleNamespace(model=FakeModel())
        self.__class__.instances.append(self)

    def solve(self):
        duals = CGDualVector((("customer", 1.0),), 0.0)
        observation = CGIterationState(
            iteration=1,
            master_objective=10.0,
            objective_improvement=None,
            column_count=1,
            current_duals=duals,
            dual_history=(),
            previous_pricing=None,
            last_action=None,
        )
        action = self.controller.select_parameters(observation)
        reward = float(self.graph["seed"])
        self.controller.complete_episode(((observation, action),), reward)
        return SimpleNamespace(
            reward=reward,
            objective=8.0,
            greedy_objective=10.0,
            elapsed_seconds=0.25,
            iteration_statistics=(),
            termination_state="controller_terminated",
        )


def test_training_reuses_agent_and_controller_across_fresh_solvers():
    FakeSolver.instances.clear()
    seen_seeds = []

    def graph_factory(seed):
        seen_seeds.append(seed)
        return {"seed": seed}

    run = train_monte_carlo(
        episodes=3,
        start_seed=7,
        epsilon_start=0.0,
        epsilon_end=0.0,
        graph_factory=graph_factory,
        solver_factory=FakeSolver,
        solver_options={"max_column_generation_iterations": 4},
    )

    assert seen_seeds == [7, 8, 9]
    assert len(FakeSolver.instances) == 3
    assert len({id(solver) for solver in FakeSolver.instances}) == 3
    assert len({id(solver.controller) for solver in FakeSolver.instances}) == 1
    assert all(solver.master.model.disposed for solver in FakeSolver.instances)
    assert all(
        solver.options["max_column_generation_iterations"] == 4
        for solver in FakeSolver.instances
    )
    assert [episode.reward for episode in run.episodes] == [7.0, 8.0, 9.0]
    assert [episode.epsilon for episode in run.episodes] == [0.0, 0.0, 0.0]
    assert run.agent.gamma == 1.0
    assert run.agent.values()


@pytest.mark.parametrize("episodes", [-1, 1.5, True])
def test_training_rejects_invalid_episode_count(episodes):
    with pytest.raises(ValueError, match="episodes"):
        train_monte_carlo(episodes=episodes)


def test_training_rejects_reserved_solver_options():
    with pytest.raises(ValueError, match="cannot override"):
        train_monte_carlo(episodes=0, solver_options={"controller": object()})


def test_cvrp_training_does_not_call_generic_environment_train(monkeypatch):
    def forbidden_train(*args, **kwargs):
        raise AssertionError("CVRP training must not use reset/step training")

    monkeypatch.setattr(MonteCarloAgent, "train", forbidden_train)
    run = train_monte_carlo(
        episodes=1,
        graph_factory=lambda seed: {"seed": seed},
        solver_factory=FakeSolver,
    )

    assert len(run.episodes) == 1
    assert run.agent.values()


def test_linear_epsilon_depends_on_total_episodes_and_floors_at_eighty_percent():
    assert linear_epsilon(0, 100) == pytest.approx(1.0)
    assert linear_epsilon(30, 100) == pytest.approx(0.64375)
    assert linear_epsilon(80, 100) == pytest.approx(0.05)
    assert linear_epsilon(99, 100) == pytest.approx(0.05)
    assert linear_epsilon(0, 1) == pytest.approx(1.0)


def test_training_sets_and_records_each_episode_epsilon():
    FakeSolver.instances.clear()
    run = train_monte_carlo(
        episodes=3,
        epsilon_start=0.8,
        epsilon_end=0.2,
        epsilon_decay_fraction=2.0 / 3.0,
        graph_factory=lambda seed: {"seed": seed},
        solver_factory=FakeSolver,
    )

    assert [solver.epsilon for solver in FakeSolver.instances] == pytest.approx(
        [0.8, 0.5, 0.2]
    )
    assert [episode.epsilon for episode in run.episodes] == pytest.approx(
        [0.8, 0.5, 0.2]
    )


@pytest.mark.parametrize(
    ("start", "end", "decay_fraction"),
    [
        (-0.1, 0.0, 0.6),
        (1.1, 0.0, 0.6),
        (0.5, -0.1, 0.6),
        (0.5, 1.1, 0.6),
        (0.2, 0.3, 0.6),
        (float("nan"), 0.0, 0.6),
        (1.0, float("inf"), 0.6),
        (True, 0.0, 0.6),
        (1.0, 0.05, 0.0),
        (1.0, 0.05, 1.1),
        (1.0, 0.05, float("nan")),
        (1.0, 0.05, True),
    ],
)
def test_training_rejects_invalid_epsilon_schedule(start, end, decay_fraction):
    with pytest.raises(ValueError, match="epsilon"):
        train_monte_carlo(
            episodes=0,
            epsilon_start=start,
            epsilon_end=end,
            epsilon_decay_fraction=decay_fraction,
        )


def test_agent_gamma_is_fixed_and_no_longer_configurable():
    agent = MonteCarloAgent(["action"])

    assert agent.gamma == 1.0
    with pytest.raises(AttributeError):
        agent.gamma = 0.5
    with pytest.raises(TypeError, match="gamma"):
        MonteCarloAgent(["action"], gamma=0.5)


def test_checkpoint_resume_matches_uninterrupted_training(tmp_path):
    checkpoint_path = tmp_path / "training.pkl"

    class InterruptingSolver(FakeSolver):
        def solve(self):
            if self.graph["seed"] == 9:
                raise RuntimeError("simulated interruption")
            return super().solve()

    with pytest.raises(RuntimeError, match="simulated interruption"):
        train_monte_carlo(
            episodes=5,
            start_seed=7,
            agent_seed=11,
            graph_factory=lambda seed: {"seed": seed},
            solver_factory=InterruptingSolver,
            checkpoint_path=str(checkpoint_path),
        )

    interrupted = load_training_checkpoint(checkpoint_path)
    assert [episode.graph_seed for episode in interrupted.completed_episodes] == [
        7,
        8,
    ]

    resumed = train_monte_carlo(
        episodes=5,
        start_seed=7,
        agent_seed=999,
        graph_factory=lambda seed: {"seed": seed},
        solver_factory=FakeSolver,
        resume_from=str(checkpoint_path),
    )
    uninterrupted = train_monte_carlo(
        episodes=5,
        start_seed=7,
        agent_seed=11,
        graph_factory=lambda seed: {"seed": seed},
        solver_factory=FakeSolver,
    )

    assert resumed.episodes == uninterrupted.episodes
    assert resumed.agent.values() == uninterrupted.agent.values()
    assert resumed.agent._visits == uninterrupted.agent._visits
    assert resumed.agent._random.getstate() == uninterrupted.agent._random.getstate()

    completed = load_training_checkpoint(checkpoint_path)
    assert len(completed.completed_episodes) == 5


def test_resume_rejects_incompatible_training_target(tmp_path):
    checkpoint_path = tmp_path / "training.pkl"
    train_monte_carlo(
        episodes=1,
        graph_factory=lambda seed: {"seed": seed},
        solver_factory=FakeSolver,
        checkpoint_path=str(checkpoint_path),
    )

    with pytest.raises(ValueError, match="total_episodes"):
        train_monte_carlo(
            episodes=2,
            graph_factory=lambda seed: {"seed": seed},
            solver_factory=FakeSolver,
            resume_from=str(checkpoint_path),
        )
