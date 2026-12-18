"""Tests for synchronized process-based Monte Carlo training."""

from types import SimpleNamespace

import pytest

from cg_controller import CGDualVector, CGIterationState
from monte_carlo_rl import encode_monte_carlo_cg_state
from train_monte_carlo_parallel import train_monte_carlo_parallel


class ParallelFakeModel:
    def dispose(self):
        pass


class ParallelFakeSolver:
    """Pickleable solver whose reward exposes the Q snapshot it received."""

    def __init__(self, graph, *, controller, verbose, **options):
        self.graph = graph
        self.controller = controller
        self.master = SimpleNamespace(model=ParallelFakeModel())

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
        state = encode_monte_carlo_cg_state(observation)
        reward = 1.0 + max(
            self.controller.agent.q_value(state, candidate)
            for candidate in self.controller.agent.actions
        )
        self.controller.complete_episode(((observation, action),), reward)
        return SimpleNamespace(
            reward=reward,
            objective=8.0,
            greedy_objective=10.0,
            elapsed_seconds=0.01,
            iteration_statistics=(),
            termination_state="controller_terminated",
        )


def parallel_graph_factory(seed):
    return {"seed": seed}


def test_q_table_is_frozen_until_all_workers_finish_the_batch():
    run = train_monte_carlo_parallel(
        episodes=8,
        workers=2,
        episodes_per_worker=2,
        epsilon_start=0.0,
        epsilon_end=0.0,
        step_size=1.0,
        graph_factory=parallel_graph_factory,
        solver_factory=ParallelFakeSolver,
    )

    # Four episodes see the initial table. The next four all see the table
    # produced at the first synchronization barrier.
    assert [episode.reward for episode in run.episodes] == [
        1.0,
        1.0,
        1.0,
        1.0,
        2.0,
        2.0,
        2.0,
        2.0,
    ]
    assert [episode.graph_seed for episode in run.episodes] == list(range(42, 50))


def test_final_parallel_batch_stops_at_exact_episode_count():
    run = train_monte_carlo_parallel(
        episodes=5,
        workers=4,
        episodes_per_worker=10,
        epsilon_start=0.0,
        epsilon_end=0.0,
        graph_factory=parallel_graph_factory,
        solver_factory=ParallelFakeSolver,
    )

    assert len(run.episodes) == 5
    assert [episode.episode for episode in run.episodes] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(("name", "value"), [("workers", 0), ("episodes_per_worker", 0)])
def test_parallel_shape_must_be_positive(name, value):
    arguments = {"workers": 4, "episodes_per_worker": 10, name: value}
    with pytest.raises(ValueError, match=name):
        train_monte_carlo_parallel(episodes=0, **arguments)
