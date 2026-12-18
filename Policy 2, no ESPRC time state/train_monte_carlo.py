"""Train the Monte Carlo controller over repeated CVRP solves.

The CVRP solver owns each episode trajectory and calls the controller's
``complete_episode`` hook after the terminal restricted-master solve. This
module supplies the experiment-level loop: one agent and controller are shared
across fresh solver instances so their Q values accumulate across episodes.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from column_generation_cvrp import CVRP, CVRPSolution
from monte_carlo_rl import (
    MONTE_CARLO_CG_ACTIONS,
    MonteCarloAgent,
    MonteCarloCGController,
    monte_carlo_cg_actions_for_state,
)
from routing_problem import build_routing_graph
from training_checkpoint import (
    TrainingCheckpoint,
    TrainingCheckpointError,
    load_training_checkpoint,
    save_training_checkpoint,
)


@dataclass(frozen=True)
class TrainingEpisode:
    """Summary of one completed training episode."""

    episode: int
    graph_seed: int
    epsilon: float
    reward: float
    objective: float
    greedy_objective: float
    elapsed_seconds: float
    decisions: int
    termination_state: str
    trajectory: tuple[tuple[Any, Any], ...]  # (state, action) pairs


@dataclass(frozen=True)
class MonteCarloTrainingRun:
    """The trained agent and immutable summaries of its training episodes."""

    agent: MonteCarloAgent
    episodes: tuple[TrainingEpisode, ...]


GraphFactory = Callable[[int], Any]
SolverFactory = Callable[..., Any]
ProgressCallback = Callable[[TrainingEpisode], None]


def _episode_summary(
    episode: int,
    graph_seed: int,
    epsilon: float,
    result: CVRPSolution,
    trajectory: list[tuple[Any, Any]],
) -> TrainingEpisode:
    return TrainingEpisode(
        episode=episode,
        graph_seed=graph_seed,
        epsilon=epsilon,
        reward=float(result.reward),
        objective=float(result.objective),
        greedy_objective=float(result.greedy_objective),
        elapsed_seconds=float(result.elapsed_seconds),
        decisions=len(result.iteration_statistics) + (
            result.termination_state == "controller_terminated"
        ),
        termination_state=str(result.termination_state),
        trajectory=tuple(trajectory),
    )


def _validate_epsilon_schedule(
    epsilon_start: float,
    epsilon_end: float,
    epsilon_decay_fraction: float,
) -> tuple[float, float, float]:
    if (
        isinstance(epsilon_start, bool)
        or isinstance(epsilon_end, bool)
        or isinstance(epsilon_decay_fraction, bool)
    ):
        raise ValueError("epsilon schedule values must be finite numbers")
    try:
        start = float(epsilon_start)
        end = float(epsilon_end)
        decay_fraction = float(epsilon_decay_fraction)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("epsilon schedule values must be finite numbers") from error
    if not all(math.isfinite(value) for value in (start, end, decay_fraction)):
        raise ValueError("epsilon schedule values must be finite numbers")
    if not 0.0 <= start <= 1.0 or not 0.0 <= end <= 1.0:
        raise ValueError("epsilon bounds must be between 0 and 1")
    if end > start:
        raise ValueError("epsilon_end cannot exceed epsilon_start")
    if not 0.0 < decay_fraction <= 1.0:
        raise ValueError("epsilon_decay_fraction must be in (0, 1]")
    return start, end, decay_fraction


def linear_epsilon(
    episode_index: int,
    episodes: int,
    *,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_fraction: float = 0.8,
) -> float:
    """Return epsilon using a linear decay over a fraction of the run."""
    if (
        isinstance(episode_index, bool)
        or not isinstance(episode_index, int)
        or episode_index < 0
    ):
        raise ValueError("episode_index must be a nonnegative integer")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 1:
        raise ValueError("episodes must be a positive integer")
    if episode_index >= episodes:
        raise ValueError("episode_index must be less than episodes")
    start, end, decay_fraction = _validate_epsilon_schedule(
        epsilon_start, epsilon_end, epsilon_decay_fraction
    )
    decay_length = decay_fraction * episodes
    decayed = start - (start - end) * episode_index / decay_length
    return max(end, decayed)


def train_monte_carlo(
    *,
    episodes: int,
    start_seed: int = 42,
    epsilon_start: float = 1.0,
    epsilon_end: float = 0.05,
    epsilon_decay_fraction: float = 0.8,
    first_visit: bool = True,
    step_size: float = 0.1,
    agent_seed: int | None = 0,
    graph_factory: GraphFactory = build_routing_graph,
    solver_factory: SolverFactory = CVRP,
    solver_options: Mapping[str, object] | None = None,
    solver_verbose: bool = False,
    progress: ProgressCallback | None = None,
    checkpoint_path: str | None = None,
    checkpoint_every: int = 1,
    resume_from: str | None = None,
) -> MonteCarloTrainingRun:
    """Train one shared Monte Carlo agent over ``episodes`` fresh CVRP solves.

    Episode ``i`` uses ``graph_factory(start_seed + i)``. The discount factor
    is fixed at one because this problem uses a sparse terminal reward. The
    injected factories make the orchestration independently testable without
    invoking Gurobi or ESPRC pricing.
    """
    if isinstance(episodes, bool) or not isinstance(episodes, int) or episodes < 0:
        raise ValueError("episodes must be a nonnegative integer")
    if isinstance(start_seed, bool) or not isinstance(start_seed, int):
        raise ValueError("start_seed must be an integer")
    if (
        isinstance(checkpoint_every, bool)
        or not isinstance(checkpoint_every, int)
        or checkpoint_every < 1
    ):
        raise ValueError("checkpoint_every must be a positive integer")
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
        summaries = []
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
        checkpoint_metadata = {
            "total_episodes": checkpoint.total_episodes,
            "start_seed": checkpoint.start_seed,
            "epsilon_start": checkpoint.epsilon_start,
            "epsilon_end": checkpoint.epsilon_end,
            "epsilon_decay_fraction": checkpoint.epsilon_decay_fraction,
            "first_visit": checkpoint.first_visit,
            "step_size": checkpoint.step_size,
            "solver_options": checkpoint.solver_options,
        }
        mismatches = [
            name
            for name, expected in expected_metadata.items()
            if checkpoint_metadata[name] != expected
        ]
        if mismatches:
            raise TrainingCheckpointError(
                "resume settings do not match checkpoint: " + ", ".join(mismatches)
            )
        if tuple(checkpoint.agent.actions) != MONTE_CARLO_CG_ACTIONS:
            raise TrainingCheckpointError(
                "checkpoint agent action space does not match CVRP actions"
            )
        if (
            checkpoint.agent.first_visit != first_visit
            or checkpoint.agent.step_size != step_size
        ):
            raise TrainingCheckpointError(
                "checkpoint agent update settings do not match its metadata"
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

    controller = MonteCarloCGController(agent, explore=True)

    for episode_index in range(len(summaries), episodes):
        episode_epsilon = linear_epsilon(
            episode_index,
            episodes,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay_fraction=epsilon_decay_fraction,
        )
        agent.epsilon = episode_epsilon
        graph_seed = start_seed + episode_index
        graph = graph_factory(graph_seed)
        solver = solver_factory(
            graph,
            controller=controller,
            verbose=solver_verbose,
            **options,
        )
        try:
            result = solver.solve()
        finally:
            master = getattr(solver, "master", None)
            model = getattr(master, "model", None)
            dispose = getattr(model, "dispose", None)
            if dispose is not None:
                dispose()

        summary = _episode_summary(
            episode_index + 1, graph_seed, episode_epsilon, result, controller.last_trajectory
        )
        summaries.append(summary)
        if len(summaries) % checkpoint_every == 0:
            write_checkpoint()
        if progress is not None:
            progress(summary)

    if checkpoint_path is not None:
        write_checkpoint()

    return MonteCarloTrainingRun(agent=agent, episodes=tuple(summaries))


def _print_progress(summary: TrainingEpisode) -> None:
    print(
        f"\n{'=' * 80}"
        f"\nEpisode {summary.episode}: seed={summary.graph_seed}, "
        f"epsilon={summary.epsilon:.6f}, "
        f"reward={summary.reward:.6f}, objective={summary.objective:.6f}, "
        f"decisions={summary.decisions}, "
        f"termination={summary.termination_state}",
        flush=True,
    )

    # Print the state-action trajectory for this episode
    print(f"\nState-Action Trajectory ({len(summary.trajectory)} decisions):")
    for idx, (state, action) in enumerate(summary.trajectory, 1):
        print(f"  {idx}. State: {state}")
        print(f"     Action: {action}")

    print(f"{'=' * 80}\n", flush=True)


def _save_policy_to_files(agent: MonteCarloAgent, base_path: str) -> tuple[Path, Path]:
    """Save policy and Q-values to both CSV and text files.

    Returns paths to the created CSV and text files.
    """
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)

    csv_path = base.with_suffix('.csv')
    txt_path = base.with_suffix('.txt')

    q_values = agent.values()
    policy = agent.policy()

    # Write CSV file
    with csv_path.open('w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['state', 'action', 'q_value', 'visits', 'is_greedy'])

        for state in sorted(q_values.keys(), key=str):
            greedy_action = policy[state]
            for action, q_val in q_values[state].items():
                visits = agent._visits.get((state, action), 0)
                is_greedy = action == greedy_action
                writer.writerow([
                    str(state),
                    str(action),
                    f"{q_val:.6f}",
                    visits,
                    is_greedy
                ])

    # Write text file
    with txt_path.open('w') as txtfile:
        txtfile.write("=" * 80 + "\n")
        txtfile.write("VISITED STATES AND ACTIONS SUMMARY\n")
        txtfile.write("=" * 80 + "\n\n")

        if not q_values:
            txtfile.write("No states visited during training.\n")
            return csv_path, txt_path

        # Count total state-action pairs
        total_pairs = sum(len(actions) for actions in q_values.values())
        total_states = len(q_values)

        txtfile.write(f"Total unique states visited: {total_states}\n")
        txtfile.write(f"Total unique state-action pairs visited: {total_pairs}\n")

        # Collect visit count statistics
        visit_counts = []
        for state in q_values:
            for action in q_values[state]:
                pair = (state, action)
                visits = agent._visits.get(pair, 0)
                visit_counts.append(visits)

        if visit_counts:
            txtfile.write(f"\nVisit count statistics:\n")
            txtfile.write(f"  Min visits: {min(visit_counts)}\n")
            txtfile.write(f"  Max visits: {max(visit_counts)}\n")
            txtfile.write(f"  Mean visits: {sum(visit_counts) / len(visit_counts):.2f}\n")
            txtfile.write(f"  Median visits: {sorted(visit_counts)[len(visit_counts) // 2]}\n")

        # Write learned policy for each state
        txtfile.write(f"\n{'-' * 80}\n")
        txtfile.write("LEARNED POLICY (greedy action per state)\n")
        txtfile.write(f"{'-' * 80}\n")

        for state in sorted(q_values.keys(), key=str):
            greedy_action = policy[state]
            greedy_q = q_values[state][greedy_action]
            pair_visits = agent._visits.get((state, greedy_action), 0)

            txtfile.write(f"\nState: {state}\n")
            txtfile.write(f"  → Best Action: {greedy_action}\n")
            txtfile.write(f"    Q-value: {greedy_q:.6f}, Visits: {pair_visits}\n")

            # Show all actions tried for this state
            actions_for_state = q_values[state]
            if len(actions_for_state) > 1:
                txtfile.write(f"  Alternative actions explored ({len(actions_for_state) - 1}):\n")
                for action in sorted(actions_for_state.keys(), key=lambda a: actions_for_state[a], reverse=True):
                    if action != greedy_action:
                        q_val = actions_for_state[action]
                        visits = agent._visits.get((state, action), 0)
                        txtfile.write(f"    • {action}: Q={q_val:.6f}, Visits={visits}\n")

        txtfile.write(f"\n{'=' * 80}\n")

    return csv_path, txt_path


def _print_visited_states_summary(agent: MonteCarloAgent) -> None:
    """Print detailed summary of all visited states and actions."""
    print("\n" + "=" * 80)
    print("VISITED STATES AND ACTIONS SUMMARY")
    print("=" * 80)

    # Get all Q-values and visit counts
    q_values = agent.values()

    if not q_values:
        print("No states visited during training.")
        return

    # Count total state-action pairs
    total_pairs = sum(len(actions) for actions in q_values.values())
    total_states = len(q_values)

    print(f"\nTotal unique states visited: {total_states}")
    print(f"Total unique state-action pairs visited: {total_pairs}")

    # Collect visit count statistics
    visit_counts = []
    for state in q_values:
        for action in q_values[state]:
            pair = (state, action)
            visits = agent._visits.get(pair, 0)
            visit_counts.append(visits)

    if visit_counts:
        print(f"\nVisit count statistics:")
        print(f"  Min visits: {min(visit_counts)}")
        print(f"  Max visits: {max(visit_counts)}")
        print(f"  Mean visits: {sum(visit_counts) / len(visit_counts):.2f}")
        print(f"  Median visits: {sorted(visit_counts)[len(visit_counts) // 2]}")

    # Print learned policy for each state
    print(f"\n{'-' * 80}")
    print("LEARNED POLICY (greedy action per state)")
    print(f"{'-' * 80}")

    policy = agent.policy()
    for state in sorted(q_values.keys(), key=str):
        greedy_action = policy[state]
        greedy_q = q_values[state][greedy_action]
        pair_visits = agent._visits.get((state, greedy_action), 0)

        print(f"\nState: {state}")
        print(f"  → Best Action: {greedy_action}")
        print(f"    Q-value: {greedy_q:.6f}, Visits: {pair_visits}")

        # Show all actions tried for this state
        actions_for_state = q_values[state]
        if len(actions_for_state) > 1:
            print(f"  Alternative actions explored ({len(actions_for_state) - 1}):")
            for action in sorted(actions_for_state.keys(), key=lambda a: actions_for_state[a], reverse=True):
                if action != greedy_action:
                    q_val = actions_for_state[action]
                    visits = agent._visits.get((state, action), 0)
                    print(f"    • {action}: Q={q_val:.6f}, Visits={visits}")

    print(f"\n{'=' * 80}\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the tabular Monte Carlo column-generation controller."
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start-seed", type=int, default=42)
    parser.add_argument("--agent-seed", type=int, default=0)
    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-end", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-fraction", type=float, default=0.8)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--checkpoint")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    parser.add_argument("--resume-from")
    parser.add_argument(
        "--policy-output",
        default="policy",
        help="Save learned policy to CSV and text files (default: 'policy' creates policy.csv and policy.txt)",
    )
    parser.add_argument(
        "--every-visit",
        action="store_true",
        help="update every state-action visit instead of only the first visit",
    )
    parser.add_argument(
        "--solver-verbose",
        action="store_true",
        help="show detailed CVRP and pricing output",
    )
    parser.add_argument(
        "--max-cg-iterations",
        type=int,
        default=30,
        help="maximum column-generation iterations in each episode",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    run = train_monte_carlo(
        episodes=args.episodes,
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
        f"Training complete: episodes={len(run.episodes)}, "
        f"learned_states={len(run.agent.values())}, "
        f"mean_reward={mean_reward:.6f}",
        flush=True,
    )

    # Print detailed visited states summary
    _print_visited_states_summary(run.agent)

    # Save policy to files if requested
    if args.policy_output:
        csv_path, txt_path = _save_policy_to_files(run.agent, args.policy_output)
        print(f"Policy saved to:\n  CSV: {csv_path}\n  Text: {txt_path}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
