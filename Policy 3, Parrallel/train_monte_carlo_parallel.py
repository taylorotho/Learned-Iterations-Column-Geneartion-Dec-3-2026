"""Synchronous four-process Monte Carlo training for the CVRP controller.

Every worker evaluates ``episodes_per_worker`` episodes against the same frozen
Q-table.  The parent waits at a barrier, applies all trajectories in episode
order, and only then starts the next batch.
"""

from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from column_generation_cvrp import CVRP
from monte_carlo_rl import (
    MONTE_CARLO_CG_ACTIONS,
    MonteCarloAgent,
    MonteCarloCGController,
    Transition,
    monte_carlo_cg_actions_for_state,
)
from routing_problem import build_routing_graph
from train_monte_carlo import (
    GraphFactory,
    MonteCarloTrainingRun,
    ProgressCallback,
    SolverFactory,
    TrainingEpisode,
    _episode_summary,
    _parser,
    _print_progress,
    _print_visited_states_summary,
    _save_policy_to_files,
    _validate_epsilon_schedule,
    linear_epsilon,
)
from training_checkpoint import (
    TrainingCheckpoint,
    TrainingCheckpointError,
    load_training_checkpoint,
    save_training_checkpoint,
)

DEFAULT_WORKERS = 4
DEFAULT_EPISODES_PER_WORKER = 10


@dataclass(frozen=True)
class _EpisodeSpec:
    episode_index: int
    graph_seed: int
    epsilon: float


@dataclass(frozen=True)
class _WorkerEpisode:
    summary: TrainingEpisode
    trajectory: tuple[Transition[Any, Any], ...]


def _terminal_trajectory(
    state_actions: tuple[tuple[Any, Any], ...], terminal_reward: float
) -> tuple[Transition[Any, Any], ...]:
    """Restore the transition rewards recorded by the non-learning controller."""
    last = len(state_actions) - 1
    return tuple(
        Transition(state, action, float(terminal_reward) if index == last else 0.0)
        for index, (state, action) in enumerate(state_actions)
    )


def _run_worker(
    worker_number: int,
    specs: tuple[_EpisodeSpec, ...],
    agent_snapshot: MonteCarloAgent,
    worker_random_seed: int,
    graph_factory: GraphFactory,
    solver_factory: SolverFactory,
    solver_options: dict[str, object],
    solver_verbose: bool,
) -> tuple[_WorkerEpisode, ...]:
    """Evaluate one worker's episodes without changing its Q-table snapshot."""
    del worker_number  # retained in the signature for diagnostics/debuggers
    agent_snapshot._random.seed(worker_random_seed)
    agent_snapshot.action_provider = monte_carlo_cg_actions_for_state
    controller = MonteCarloCGController(agent_snapshot, explore=True, learn=False)
    completed = []

    for spec in specs:
        agent_snapshot.epsilon = spec.epsilon
        graph = graph_factory(spec.graph_seed)
        solver = solver_factory(
            graph,
            controller=controller,
            verbose=solver_verbose,
            **solver_options,
        )
        try:
            result = solver.solve()
        finally:
            master = getattr(solver, "master", None)
            model = getattr(master, "model", None)
            dispose = getattr(model, "dispose", None)
            if dispose is not None:
                dispose()

        state_actions = tuple(controller.last_trajectory)
        summary = _episode_summary(
            spec.episode_index + 1,
            spec.graph_seed,
            spec.epsilon,
            result,
            list(state_actions),
        )
        completed.append(
            _WorkerEpisode(
                summary=summary,
                trajectory=_terminal_trajectory(state_actions, result.reward),
            )
        )

    return tuple(completed)


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def train_monte_carlo_parallel(
    *,
    episodes: int,
    workers: int = DEFAULT_WORKERS,
    episodes_per_worker: int = DEFAULT_EPISODES_PER_WORKER,
    start_seed: int = 42,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_fraction: float = 0.8,
    first_visit: bool = True,
    step_size: float = 0.1,
    agent_seed: int | None = 0,
    graph_factory: GraphFactory = build_routing_graph,
    solver_factory: SolverFactory = CVRP,
    solver_options: dict[str, object] | None = None,
    solver_verbose: bool = False,
    progress: ProgressCallback | None = None,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 1,
    resume_from: str | None = None,
) -> MonteCarloTrainingRun:
    """Train in synchronized batches of ``workers * episodes_per_worker``.

    The final batch may contain fewer episodes. Each batch reads one frozen
    Q-table snapshot. Its trajectories are applied by the parent in ascending
    episode order only after every worker in that batch has returned.
    """
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 0:
        raise ValueError("episodes must be a nonnegative integer")
    if isinstance(start_seed, bool) or not isinstance(start_seed, int):
        raise ValueError("start_seed must be an integer")
    workers = _positive_integer("workers", workers)
    episodes_per_worker = _positive_integer(
        "episodes_per_worker", episodes_per_worker
    )
    checkpoint_every = _positive_integer("checkpoint_every", checkpoint_every)
    epsilon_start, epsilon_end, epsilon_decay_fraction = _validate_epsilon_schedule(
        epsilon_start, epsilon_end, epsilon_decay_fraction
    )

    options = dict(solver_options or {})
    reserved = {"controller", "verbose"}.intersection(options)
    if reserved:
        names = ", ".join(sorted(reserved))
        raise ValueError(f"solver_options cannot override: {names}")

    if resume_from is None:
        agent = MonteCarloAgent(
            actions=MONTE_CARLO_CG_ACTIONS,
            epsilon=epsilon_start,
            first_visit=first_visit,
            step_size=step_size,
            seed=agent_seed,
        )
        summaries: list[TrainingEpisode] = []
    else:
        checkpoint = load_training_checkpoint(resume_from)
        expected_metadata = {
            "total_episodes": episodes,
            "start_seed": start_seed,
            "epsilon_start": epsilon_start,
            "epsilon_end": epsilon_end,
            "epsilon_decay_fraction": epsilon_decay_fraction,
            "first_visit": first_visit,
            "step_size": step_size,
            "solver_options": options,
        }
        mismatches = [
            name
            for name, expected in expected_metadata.items()
            if getattr(checkpoint, name) != expected
        ]
        if mismatches:
            raise TrainingCheckpointError(
                "resume settings do not match checkpoint: " + ", ".join(mismatches)
            )
        if tuple(checkpoint.agent.actions) != MONTE_CARLO_CG_ACTIONS:
            raise TrainingCheckpointError(
                "checkpoint agent action space does not match CVRP actions"
            )
        if not all(
            isinstance(summary, TrainingEpisode)
            for summary in checkpoint.completed_episodes
        ):
            raise TrainingCheckpointError(
                "checkpoint contains invalid episode summaries"
            )
        agent = checkpoint.agent
        summaries = list(checkpoint.completed_episodes)
        if checkpoint_path is None:
            checkpoint_path = resume_from

    def write_checkpoint() -> None:
        if checkpoint_path is None:
            return
        save_training_checkpoint(
            checkpoint_path,
            TrainingCheckpoint(
                total_episodes=episodes,
                start_seed=start_seed,
                epsilon_start=epsilon_start,
                epsilon_end=epsilon_end,
                epsilon_decay_fraction=epsilon_decay_fraction,
                first_visit=first_visit,
                step_size=step_size,
                solver_options=options.copy(),
                agent=agent,
                completed_episodes=tuple(summaries),
            ),
        )

    agent.action_provider = monte_carlo_cg_actions_for_state

    batch_capacity = workers * episodes_per_worker
    next_episode = len(summaries)
    last_checkpoint_count = len(summaries)

    if next_episode < episodes:
        spawn_context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=spawn_context
        ) as executor:
            while next_episode < episodes:
                batch_end = min(episodes, next_episode + batch_capacity)
                specs = tuple(
                    _EpisodeSpec(
                        episode_index=index,
                        graph_seed=start_seed + index,
                        epsilon=linear_epsilon(
                            index,
                            episodes,
                            epsilon_start=epsilon_start,
                            epsilon_end=epsilon_end,
                            epsilon_decay_fraction=epsilon_decay_fraction,
                        ),
                    )
                    for index in range(next_episode, batch_end)
                )
                assignments = tuple(
                    specs[offset : offset + episodes_per_worker]
                    for offset in range(0, len(specs), episodes_per_worker)
                )

                # Advancing only the parent RNG makes worker streams distinct and
                # keeps checkpoint/resume deterministic at batch boundaries.
                futures = [
                    executor.submit(
                        _run_worker,
                        worker_number,
                        assignment,
                        agent,
                        agent._random.randrange(2**63),
                        graph_factory,
                        solver_factory,
                        options,
                        solver_verbose,
                    )
                    for worker_number, assignment in enumerate(assignments)
                ]

                evaluated = [episode for future in futures for episode in future.result()]
                evaluated.sort(key=lambda item: item.summary.episode)

                # This is the synchronization barrier: no shared Q-value changes
                # until every episode in the batch has finished evaluation.
                for episode in evaluated:
                    agent.update(episode.trajectory)
                if evaluated:
                    agent.epsilon = evaluated[-1].summary.epsilon
                    summaries.extend(episode.summary for episode in evaluated)
                    if progress is not None:
                        for episode in evaluated:
                            progress(episode.summary)

                next_episode = batch_end
                if len(summaries) - last_checkpoint_count >= checkpoint_every:
                    write_checkpoint()
                    last_checkpoint_count = len(summaries)

    if checkpoint_path is not None:
        write_checkpoint()

    return MonteCarloTrainingRun(agent=agent, episodes=tuple(summaries))


# Convenient drop-in name for callers that import this module directly.
train_monte_carlo = train_monte_carlo_parallel


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    parser.description = (
        "Train the Monte Carlo column-generation controller with synchronized "
        "parallel episode batches."
    )
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    parser.add_argument(
        "--episodes-per-worker", type=int, default=DEFAULT_EPISODES_PER_WORKER
    )
    args = parser.parse_args(argv)
    run = train_monte_carlo_parallel(
        episodes=args.episodes,
        workers=args.workers,
        episodes_per_worker=args.episodes_per_worker,
        start_seed=args.start_seed,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay_fraction=args.epsilon_decay_fraction,
        first_visit=not args.every_visit,
        step_size=args.step_size,
        agent_seed=args.agent_seed,
        solver_options={
            "max_column_generation_iterations": args.max_cg_iterations,
        },
        solver_verbose=args.solver_verbose,
        progress=_print_progress,
        checkpoint_path=args.checkpoint,
        checkpoint_every=args.checkpoint_every,
        resume_from=args.resume_from,
    )
    mean_reward = (
        sum(episode.reward for episode in run.episodes) / len(run.episodes)
        if run.episodes
        else 0.0
    )
    print(
        f"Parallel training complete: episodes={len(run.episodes)}, "
        f"workers={args.workers}, episodes_per_worker={args.episodes_per_worker}, "
        f"learned_states={len(run.agent.values())}, "
        f"mean_reward={mean_reward:.6f}",
        flush=True,
    )
    _print_visited_states_summary(run.agent)
    if args.policy_output:
        csv_path, txt_path = _save_policy_to_files(run.agent, args.policy_output)
        print(f"Policy saved to:\n  CSV: {csv_path}\n  Text: {txt_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
