"""Regression coverage for duplicate pricing columns."""

from types import SimpleNamespace

import pytest

nx = pytest.importorskip("networkx")
pytest.importorskip("gurobipy")

from column_generation_cvrp import CVRP
from dynamic_programming import PricedRoute


def two_customer_graph():
    graph = nx.Graph(capacity=2, max_vehicles=1)
    graph.add_node("depot", node_type="depot", demand=0)
    graph.add_node("a", node_type="customer", demand=1)
    graph.add_node("b", node_type="customer", demand=1)
    graph.add_edge("depot", "a", weight=2)
    graph.add_edge("depot", "b", weight=2)
    graph.add_edge("a", "b", weight=1)
    return graph


@pytest.mark.gurobi
def test_duplicate_priced_column_is_not_added():
    solver = CVRP(two_customer_graph())
    duplicate = PricedRoute(
        path=("depot", "a", "b", "depot"),
        customers=("a", "b"),
        depot="depot",
        load=2,
        true_cost=5,
        reduced_cost=-1,
    )
    pricing = SimpleNamespace(
        routes=[duplicate],
        negative_route_count=1,
        exhausted=True,
        labels_created=1,
        elapsed_seconds=0.0,
    )
    solver.subproblem = SimpleNamespace(update=lambda *args, **kwargs: pricing)

    try:
        solver._generate_routes()

        assert len(solver.routes) == 1
        assert solver.iteration_statistics[-1]["columns_added"] == 0
    finally:
        solver.master.model.dispose()
