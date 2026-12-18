from pathlib import Path
import sys

import networkx as nx
import pytest

TEST_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEST_DIR))

import compare as comparison  # noqa: E402
from compare import parse_args  # noqa: E402
from cvrp_instance import (  # noqa: E402
    graph_from_dict,
    graph_to_dict,
    validate_set_cover_solution,
)
from policy_solver import (  # noqa: E402
    _infer_rl_dir,
    _load_checkpoint_policy,
    _load_exported_policy,
)


def small_graph():
    graph = nx.complete_graph(4)
    graph.graph.update(capacity=4, max_vehicles=2, max_distance=20)
    graph.nodes[0].update(node_type="customer", demand=2, pos=(0.0, 0.0))
    graph.nodes[1].update(node_type="customer", demand=2, pos=(1.0, 0.0))
    graph.nodes[2].update(node_type="customer", demand=2, pos=(2.0, 0.0))
    graph.nodes[3].update(node_type="depot", demand=0, pos=(0.0, 1.0), name="D")
    for first, second in graph.edges:
        graph[first][second]["weight"] = 1
    return graph


def test_validator_accepts_set_cover_duplicates():
    metrics = validate_set_cover_solution(
        small_graph(), ((3, 0, 1, 3), (3, 1, 2, 3)), expected_objective=6
    )
    assert metrics.duplicate_visits == 1
    assert metrics.route_count == 2


def test_validator_rejects_missing_customer():
    with pytest.raises(ValueError, match="does not cover"):
        validate_set_cover_solution(small_graph(), ((3, 0, 1, 3),))


def test_instance_round_trip():
    graph = small_graph()
    restored = graph_from_dict(graph_to_dict(graph, seed=42))
    assert restored.graph == graph.graph
    assert dict(restored.nodes(data=True)) == dict(graph.nodes(data=True))
    assert restored[0][3]["weight"] == 1


def test_policy_2_uses_one_action_per_remaining_time_bin():
    rl_dir = TEST_DIR.parent / "rl_montecarlo_for_cg"
    sys.path.insert(0, str(rl_dir))
    try:
        from monte_carlo_rl import RemainingPricingTimeBin

        policy, remaining_only = _load_exported_policy(TEST_DIR / "policy_2.csv")
    finally:
        sys.path.remove(str(rl_dir))
    assert remaining_only is True
    assert len(policy) == 6
    action = policy[RemainingPricingTimeBin.SECONDS_60_50]
    assert action.pricing_max_labels == 200_000
    assert action.max_columns_per_iteration == 350


def test_legacy_policy_checkpoint_loads_with_dual_change_states():
    root = TEST_DIR.parent
    rl_dir = root / "rl_montecarlo_for_cg"
    sys.path.insert(0, str(rl_dir))
    try:
        from monte_carlo_rl import DualChangeBin
        from training_checkpoint import load_training_checkpoint

        checkpoint = load_training_checkpoint(rl_dir / "rl_model" / "training.pkl")
        states = tuple(checkpoint.agent.values())
    finally:
        sys.path.remove(str(rl_dir))

    assert states
    assert all(isinstance(state.dual_change, DualChangeBin) for state in states)
    assert {state.dual_change.value for state in states} > {"NA"}

def test_q_table_loads_from_previous_pricing_state_recording():
    root = TEST_DIR.parent
    checkpoint = root / "rl_montecarlo_for_cg" / "rl_model" / "training.pkl"

    policy = _load_checkpoint_policy(checkpoint)

    assert policy
    assert all(hasattr(state, "pricing_time") for state in policy)
    assert all(hasattr(state, "remaining_pricing_time") for state in policy)


def test_q_table_loads_from_remaining_time_only_recording():
    root = TEST_DIR.parent
    rl_dir = root / "rl_montecarlo_for_cg_but_no_previous_pricing_state"
    checkpoint = rl_dir / "rl_model" / "training_remaining_time.pkl"

    policy = _load_checkpoint_policy(checkpoint)

    assert policy
    assert _infer_rl_dir(checkpoint) == rl_dir
    assert all(tuple(vars(state)) == ("remaining_pricing_time",) for state in policy)

def test_label_selects_named_output_folder():
    args = parse_args(["--label", "remaining-time", "--generate-only"])
    assert args.output_dir == TEST_DIR / "output_remaining-time"


def test_label_cannot_be_combined_with_output_dir():
    with pytest.raises(SystemExit):
        parse_args(["--label", "run", "--output-dir", "elsewhere"])

def test_remaining_time_csv_recording_loads():
    root = TEST_DIR.parent
    rl_dir = root / "rl_montecarlo_for_cg_but_no_previous_pricing_state"
    csv_path = rl_dir / "policy_remaining_time.csv"

    policy, remaining_only = _load_exported_policy(csv_path)

    assert remaining_only is True
    assert len(policy) == 7
