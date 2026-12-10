"""Integration tests and executable specifications for the CVRP driver."""

import math

import pytest

nx = pytest.importorskip("networkx")
gp = pytest.importorskip("gurobipy")

from column_generation_cvrp import CVRP, CVRPSolution, MasterProblem


def known_optimum_graph(*, capacity=2, max_vehicles=1):
    """Return a two-customer CVRP whose one-route optimum costs five."""
    graph = nx.Graph(
        capacity=capacity,
        max_vehicles=max_vehicles,
        max_distance=math.inf,
    )
    graph.add_node("depot", node_type="depot", demand=0)
    graph.add_node("a", node_type="customer", demand=1)
    graph.add_node("b", node_type="customer", demand=1)
    graph.add_edge("depot", "a", weight=2)
    graph.add_edge("depot", "b", weight=2)
    graph.add_edge("a", "b", weight=1)
    return graph


@pytest.fixture(scope="module", autouse=True)
def usable_gurobi():
    """Skip solver integration tests if Gurobi cannot create a model."""
    try:
        probe = gp.Model("license_probe")
    except gp.GurobiError as error:
        pytest.skip(f"a usable Gurobi license is required: {error}")
    else:
        probe.dispose()


@pytest.mark.gurobi
def test_initial_routes_are_aligned_feasible_and_cover_exactly_once():
    solver = CVRP(known_optimum_graph())
    try:
        solver._initialize_routes()

        assert len(solver.routes) == len(solver.route_incidence)
        assert len(solver.routes) == len(solver.route_costs)
        assert len(solver.routes) <= solver.max_vehicles
        for customer in solver.customers:
            assert sum(row[customer] for row in solver.route_incidence) == 1
        for path, cost in zip(solver.routes, solver.route_costs):
            assert path[0] == path[-1] == "depot"
            load = sum(solver.demands[node] for node in path[1:-1])
            assert load <= solver.capacity
            expected_cost = sum(
                solver.travel_costs[first, second]
                for first, second in zip(path, path[1:])
            )
            assert cost == pytest.approx(expected_cost)
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_pricing_route_limit_covers_max_columns_per_iteration():
    solver = CVRP(
        known_optimum_graph(),
        pricing_max_routes=500,
        max_columns_per_iteration=2_000,
    )
    try:
        assert solver.pricing_max_routes == 2_000
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_master_adds_and_uses_an_improving_column():
    master = MasterProblem()
    try:
        master.setup(
            [{"a": 1, "b": 0}, {"a": 0, "b": 1}],
            [4.0, 4.0],
            ("a", "b"),
            max_vehicles=2,
            route_paths=[
                ["depot", "a", "depot"],
                ["depot", "b", "depot"],
            ],
        )
        master.update({"a": 1, "b": 1}, route_cost=5.0, index=2)
        master.model.optimize()

        assert master.model.Status == gp.GRB.OPTIMAL
        assert len(master.vars) == 3
        assert master.vars[2].X == pytest.approx(1.0)
        assert master.model.ObjVal == pytest.approx(5.0)
    finally:
        master.model.dispose()


@pytest.mark.gurobi
def test_initialization_reports_infeasible_fleet_capacity():
    graph = known_optimum_graph(capacity=1, max_vehicles=1)
    solver = CVRP(graph)
    try:
        with pytest.raises(ValueError, match="exceeds fleet capacity"):
            solver._initialize_routes()
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_column_generation_converges():
    solver = CVRP(known_optimum_graph())
    try:
        solver._generate_routes()
        assert solver.master.model.Status == gp.GRB.OPTIMAL
    finally:
        solver.master.model.dispose()


@pytest.mark.gurobi
def test_small_instance_returns_known_optimum():
    solver = CVRP(known_optimum_graph())
    try:
        result = solver.solve()
        assert isinstance(result, CVRPSolution)
        assert result.status == gp.GRB.OPTIMAL
        assert result.objective == pytest.approx(5.0)
        assert result.selected_routes in (
            (("depot", "a", "b", "depot"),),
            (("depot", "b", "a", "depot"),),
        )
    finally:
        solver.master.model.dispose()
