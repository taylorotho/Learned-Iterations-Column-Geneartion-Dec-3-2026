"""Evaluation-only adapter around the trained Monte Carlo CG policy."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import csv
from pathlib import Path
import re
import sys

from cvrp_instance import validate_set_cover_solution


ROOT = Path(__file__).resolve().parents[1]
RL_DIR = ROOT / "rl_montecarlo_for_cg"
RL_REMAINING_TIME_DIR = ROOT / "rl_montecarlo_for_cg_but_no_previous_pricing_state"
RL_DIRS = (RL_DIR, RL_REMAINING_TIME_DIR)


@dataclass(frozen=True)
class PolicyResult:
    status: str
    objective: float
    routes: tuple[tuple[int, ...], ...]
    elapsed_seconds: float
    lp_bound: float
    termination_state: str
    duplicate_visits: int


_STATE_PATTERN = re.compile(
    r"PricingTimeBin\.([A-Z0-9_]+).*RemainingPricingTimeBin\.([A-Z0-9_]+)"
)
_REMAINING_PATTERN = re.compile(r"RemainingPricingTimeBin\.([A-Z0-9_]+)")
_ACTION_PATTERN = re.compile(
    r"CGIterationAction\(pricing_max_labels=(None|\d+), "
    r"max_columns_per_iteration=(\d+)\)"
)


def _infer_rl_dir(source_path: Path, rl_dir: Path | None = None) -> Path:
    """Select the RL implementation that created a policy or checkpoint."""
    if rl_dir is not None:
        selected = Path(rl_dir).resolve()
        if not selected.is_dir():
            raise FileNotFoundError(f"RL source directory not found: {selected}")
        return selected

    source = Path(source_path).resolve()
    for candidate in RL_DIRS:
        if source.is_relative_to(candidate.resolve()):
            return candidate
    return RL_DIR


@contextmanager
def _rl_imports(rl_dir: Path):
    """Temporarily import common-named modules from exactly one RL variant."""
    module_names = {
        path.stem for candidate in RL_DIRS for path in candidate.glob("*.py")
    }
    saved_modules = {
        name: sys.modules[name] for name in module_names if name in sys.modules
    }
    for name in module_names:
        sys.modules.pop(name, None)
    sys.path.insert(0, str(rl_dir))
    try:
        yield
    finally:
        for name in module_names:
            sys.modules.pop(name, None)
        sys.modules.update(saved_modules)
        try:
            sys.path.remove(str(rl_dir))
        except ValueError:
            pass


def _load_exported_policy_in_context(policy_path: Path):
    """Load Policy 1.0 or remaining-time-only Policy 2.0 from CSV."""
    from cg_controller import CGIterationAction, TERMINATE_ACTION
    from monte_carlo_rl import RemainingPricingTimeBin

    policy = {}
    with policy_path.open(newline="") as source:
        reader = csv.DictReader(source)
        summarized_remaining = "remaining_time" in (reader.fieldnames or ())
        remaining_only = summarized_remaining
        for row in reader:
            if summarized_remaining:
                action_match = _ACTION_PATTERN.fullmatch(row["action"])
                if action_match is None:
                    raise ValueError(f"cannot parse policy action: {row['action']}")
                label_text, column_text = action_match.groups()
                policy[RemainingPricingTimeBin[row["remaining_time"]]] = CGIterationAction(
                    pricing_max_labels=None if label_text == "None" else int(label_text),
                    max_columns_per_iteration=int(column_text),
                )
                continue
            if row["is_greedy"].lower() != "true":
                continue
            state_match = _STATE_PATTERN.search(row["state"])
            if state_match is None:
                remaining_match = _REMAINING_PATTERN.search(row["state"])
                if remaining_match is None:
                    raise ValueError(f"cannot parse policy state: {row['state']}")
                remaining_only = True
                state = RemainingPricingTimeBin[remaining_match.group(1)]
            else:
                from monte_carlo_rl import PricingTimeBin
                state = (
                    PricingTimeBin[state_match.group(1)],
                    RemainingPricingTimeBin[state_match.group(2)],
                )
            if row["action"] == "CGTerminationAction()":
                action = TERMINATE_ACTION
            else:
                action_match = _ACTION_PATTERN.fullmatch(row["action"])
                if action_match is None:
                    raise ValueError(f"cannot parse policy action: {row['action']}")
                label_text, column_text = action_match.groups()
                action = CGIterationAction(
                    pricing_max_labels=None if label_text == "None" else int(label_text),
                    max_columns_per_iteration=int(column_text),
                )
            policy[state] = action
    if not policy:
        raise ValueError(f"no greedy actions found in {policy_path}")
    return policy, remaining_only


def _load_exported_policy(policy_path: Path, rl_dir: Path | None = None):
    """Load an exported CSV using the classes from its RL variant."""
    selected_dir = _infer_rl_dir(policy_path, rl_dir)
    active = sys.modules.get("monte_carlo_rl")
    if (
        rl_dir is None and active is not None
        and Path(active.__file__).resolve().is_relative_to(selected_dir.resolve())
    ):
        return _load_exported_policy_in_context(policy_path)
    with _rl_imports(selected_dir):
        return _load_exported_policy_in_context(policy_path)


def _load_checkpoint_agent_in_context(checkpoint_path: Path):
    """Load the agent containing a trusted checkpoint Q-table."""
    from training_checkpoint import load_training_checkpoint

    checkpoint = load_training_checkpoint(checkpoint_path)
    if not checkpoint.agent.values():
        raise ValueError(f"checkpoint Q-table is empty: {checkpoint_path}")
    return checkpoint.agent


def _load_checkpoint_policy_in_context(checkpoint_path: Path):
    """Load the frozen greedy Q-table policy from a trusted checkpoint."""
    policy = _load_checkpoint_agent_in_context(checkpoint_path).policy()
    return policy


def _load_checkpoint_policy(checkpoint_path: Path, rl_dir: Path | None = None):
    """Load a checkpoint policy using the classes from its RL variant."""
    selected_dir = _infer_rl_dir(checkpoint_path, rl_dir)
    with _rl_imports(selected_dir):
        return _load_checkpoint_policy_in_context(checkpoint_path)


def solve_with_policy(
    graph, policy_path: Path, rl_dir: Path | None = None,
) -> PolicyResult:
    """Evaluate a frozen CSV policy or checkpoint Q-table without learning."""
    policy_path = Path(policy_path)
    selected_dir = _infer_rl_dir(policy_path, rl_dir)
    with _rl_imports(selected_dir):
        from column_generation_cvrp import CVRP
        from monte_carlo_rl import encode_monte_carlo_cg_state

        is_checkpoint = policy_path.suffix.lower() in {".pkl", ".pickle"}
        if is_checkpoint:
            agent = _load_checkpoint_agent_in_context(policy_path)
            table = None
            remaining_only = False
        else:
            table, remaining_only = _load_exported_policy_in_context(policy_path)

        class FrozenPolicy:
            def select_parameters(self, observation):
                encoded = encode_monte_carlo_cg_state(observation)
                if is_checkpoint:
                    return agent.greedy_action(encoded)
                key = (
                    encoded.remaining_pricing_time
                    if remaining_only
                    else (encoded.pricing_time, encoded.remaining_pricing_time)
                )
                try:
                    return table[key]
                except KeyError as error:
                    raise RuntimeError(
                        f"policy source {policy_path} has no action for state "
                        f"{encoded!r}"
                    ) from error

        result = CVRP(graph, controller=FrozenPolicy(), verbose=False).solve()

    metrics = validate_set_cover_solution(
        graph, result.selected_routes, expected_objective=result.objective
    )
    return PolicyResult(
        status=result.status_name,
        objective=metrics.objective,
        routes=tuple(tuple(route) for route in result.selected_routes),
        elapsed_seconds=float(result.elapsed_seconds),
        lp_bound=float(result.lp_bound),
        termination_state=str(result.termination_state),
        duplicate_visits=metrics.duplicate_visits,
    )
