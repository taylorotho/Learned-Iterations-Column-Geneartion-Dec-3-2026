"""Tests for per-iteration CG control."""

from types import SimpleNamespace

import pytest

nx = pytest.importorskip("networkx")
gp = pytest.importorskip("gurobipy")

from cg_controller import CGIterationAction, TERMINATE_ACTION
from column_generation_cvrp import CVRP


def small_graph():
    graph = nx.Graph(capacity=2, max_vehicles=1)
    graph.add_node("depot", node_type="depot", demand=0)
    graph.add_node("a", node_type="customer", demand=1)
    graph.add_node("b", node_type="customer", demand=1)
    graph.add_edge("depot", "a", weight=2)
    graph.add_edge("depot", "b", weight=2)
    graph.add_edge("a", "b", weight=1)
    return graph


class RecordingController:
    def __init__(self, action):
        self.action = action
        self.observations = []

    def select_parameters(self, observation):
        self.observations.append(observation)
        return self.action


class EmptyPricing:
    def __init__(self, *, exhausted):
        self.exhausted = exhausted
        self.calls = []

    def update(self, duals, **kwargs):
        self.calls.append((dict(duals), dict(kwargs)))
        return SimpleNamespace(
            routes=(),
            exhausted=self.exhausted,
            labels_created=7,
            negative_route_count=0,
            elapsed_seconds=0.01,
        )


@pytest.fixture(scope="module", autouse=True)
def usable_gurobi():
    try:
        probe = gp.Model("license_probe_controller")
    except gp.GurobiError as error:
        pytest.skip(f"a usable Gurobi license is required: {error}")
    else:
        probe.dispose()



@pytest.mark.gurobi
def test_controller_is_called_once_per_iteration_and_limits_are_forwarded():
    action = CGIterationAction(123, 4)
    controller = RecordingController(action)
    solver = CVRP(
        small_graph(),
        controller=controller,
        max_column_generation_iterations=3,
        verbose=False,
    )
    fake_pricing = EmptyPricing(exhausted=False)
    solver.subproblem = fake_pricing
    try:
        solver._generate_routes()

        assert len(controller.observations) == 3
        assert len(fake_pricing.calls) == 3
        assert all(call[1]["max_labels"] == 123 for call in fake_pricing.calls)
        assert all(call[1]["max_routes"] >= 4 for call in fake_pricing.calls)
        assert all(
            row["max_columns_per_iteration"] == 4
            for row in solver.iteration_statistics
        )
    finally:
        solver.master.model.dispose()



@pytest.mark.gurobi
def test_first_iteration_has_no_dual_history_and_solve_resets_history():
    action = CGIterationAction(50, 2)
    controller = RecordingController(action)
    solver = CVRP(small_graph(), controller=controller, verbose=False)
    fake_pricing = EmptyPricing(exhausted=True)
    solver.subproblem = fake_pricing
    try:
        solver.solve()
        solver.solve()

        assert len(controller.observations) == 2
        for observation in controller.observations:
            assert observation.iteration == 1
            assert observation.dual_history == ()
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_default_controller_preserves_constructor_values():
    solver = CVRP(
        small_graph(),
        pricing_max_labels=77,
        max_columns_per_iteration=3,
        verbose=False,
    )
    fake_pricing = EmptyPricing(exhausted=True)
    solver.subproblem = fake_pricing
    try:
        solver._generate_routes()

        assert solver.iteration_statistics[0]["pricing_max_labels"] == 77
        assert solver.iteration_statistics[0]["max_columns_per_iteration"] == 3
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_termination_action_skips_pricing_and_solves_current_integer_master():
    controller = RecordingController(TERMINATE_ACTION)
    solver = CVRP(small_graph(), controller=controller, verbose=False)
    fake_pricing = EmptyPricing(exhausted=True)
    solver.subproblem = fake_pricing
    try:
        result = solver.solve()

        assert solver.termination_state == "controller_terminated"
        assert result.termination_state == "controller_terminated"
        assert fake_pricing.calls == []
        assert result.objective == result.greedy_objective
        assert result.reward == pytest.approx(0.0)
    finally:
        solver.master.model.dispose()
