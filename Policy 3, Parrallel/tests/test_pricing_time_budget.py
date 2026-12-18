"""Integration tests for the cumulative 60-second ESPRC budget."""

import math
from types import SimpleNamespace

import pytest

nx = pytest.importorskip("networkx")
gp = pytest.importorskip("gurobipy")

from cg_controller import CGDualVector, CGIterationAction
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


class FixedController:
    def __init__(self):
        self.action = CGIterationAction(100, 2)
        self.observations = []

    def select_parameters(self, observation):
        self.observations.append(observation)
        return self.action


class TimedPricing:
    def __init__(self, results):
        self.results = iter(results)
        self.time_limits = []

    def update(self, duals, **kwargs):
        self.time_limits.append(kwargs["time_limit_seconds"])
        elapsed, exhausted = next(self.results)
        return SimpleNamespace(
            routes=(),
            exhausted=exhausted,
            labels_created=7,
            negative_route_count=0,
            elapsed_seconds=elapsed,
        )


@pytest.fixture(scope="module", autouse=True)
def usable_gurobi():
    try:
        probe = gp.Model("license_probe_budget")
    except gp.GurobiError as error:
        pytest.skip(f"a usable Gurobi license is required: {error}")
    else:
        probe.dispose()


@pytest.mark.gurobi
def test_each_call_is_capped_by_remaining_budget_and_stops_at_sixty():
    controller = FixedController()
    solver = CVRP(
        small_graph(),
        controller=controller,
        max_column_generation_iterations=5,
        verbose=False,
    )
    pricing = TimedPricing([(25.0, False), (35.0, False)])
    solver.subproblem = pricing
    try:
        solver._generate_routes()

        assert pricing.time_limits == pytest.approx([60.0, 35.0])
        assert solver.cumulative_pricing_seconds == pytest.approx(60.0)
        assert solver.termination_state == "pricing_time_limit"
        assert len(controller.observations) == 2
        assert controller.observations[1].remaining_pricing_seconds == pytest.approx(35.0)
        assert solver.iteration_statistics[-1]["remaining_pricing_seconds"] == 0.0
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_budget_state_resets_between_solves():
    controller = FixedController()
    solver = CVRP(small_graph(), controller=controller, verbose=False)
    pricing = TimedPricing([(60.0, False), (60.0, False)])
    solver.subproblem = pricing
    try:
        solver.solve()
        solver.solve()

        assert len(controller.observations) == 2
        assert all(item.cumulative_pricing_seconds == 0.0 for item in controller.observations)
        assert all(item.remaining_pricing_seconds == 60.0 for item in controller.observations)
        assert pricing.time_limits == pytest.approx([60.0, 60.0])
    finally:
        solver.master.model.dispose()
