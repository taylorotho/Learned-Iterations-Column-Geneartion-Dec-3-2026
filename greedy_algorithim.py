"""Deterministic construction of an initial feasible CVRP route set."""

from __future__ import annotations

import math
import sys
from typing import Hashable, NamedTuple

import networkx as nx

EPS = 1e-9
MAX_SEARCH_STATES = 50_000


class GreedyRouteSet(NamedTuple):
    """Index-aligned route paths, customer incidences, and route costs."""

    route_paths: list[list[Hashable]]
    route_incidence: list[dict[Hashable, int]]
    route_costs: list[float]


def validate_closed_routes(route_paths, expected_routes):
    """Validate that every route returns to the depot where it started."""
    if len(route_paths) != expected_routes:
        raise ValueError("route_paths must contain one path for each route column")
    for route, path in enumerate(route_paths):
        if len(path) < 3:
            raise ValueError(
                f"route {route} must contain a depot, a customer, and the depot"
            )
        if path[0] != path[-1]:
            raise ValueError(
                f"route {route} does not return home: it starts at "
                f"{path[0]!r} and ends at {path[-1]!r}"
            )


def _finite_nonnegative(value, description):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be numeric") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{description} must be finite and nonnegative")
    return number


def _vehicle_count(value):
    if isinstance(value, bool):
        raise ValueError("max_vehicles must be a nonnegative integer")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("max_vehicles must be a nonnegative integer") from error
    if number != value or number < 0:
        raise ValueError("max_vehicles must be a nonnegative integer")
    return number


def build_greedy_routes(
    routing_graph,
    *,
    capacity=None,
    max_vehicles=None,
    max_route_distance=None,
    weight="weight",
):
    """Construct a feasible CVRP route set directly from the routing graph.

    Customers are considered in decreasing-demand order. Cheapest feasible
    insertions are tried first, followed by new single-customer routes. The
    search backtracks deterministically when a greedy choice makes later
    customers infeasible, and is bounded by MAX_SEARCH_STATES.
    """
    if not isinstance(routing_graph, nx.Graph):
        raise TypeError("routing_graph must be a NetworkX graph")
    if routing_graph.is_multigraph():
        raise TypeError("MultiGraph inputs are not supported")
    if not isinstance(weight, str) or not weight:
        raise ValueError("weight must be a nonempty edge-attribute name")

    node_index = {node: index for index, node in enumerate(routing_graph.nodes)}
    customers, depots, demands = [], [], {}
    for node, data in routing_graph.nodes(data=True):
        node_type = data.get("node_type")
        if node_type == "customer":
            if "demand" not in data:
                raise ValueError(f"customer {node!r} is missing demand")
            demands[node] = _finite_nonnegative(
                data["demand"], f"demand for customer {node!r}"
            )
            customers.append(node)
        elif node_type == "depot":
            if "demand" not in data:
                raise ValueError(f"depot {node!r} is missing demand")
            depot_demand = _finite_nonnegative(
                data["demand"], f"demand for depot {node!r}"
            )
            if depot_demand != 0:
                raise ValueError(f"depot {node!r} must have demand 0")
            depots.append(node)
        else:
            raise ValueError(
                f"node {node!r} must have node_type='customer' or 'depot'"
            )
    if not customers:
        raise ValueError("routing graph must contain at least one customer")
    if not depots:
        raise ValueError("routing graph must contain at least one depot")

    if capacity is None:
        if "capacity" not in routing_graph.graph:
            raise ValueError(
                "capacity was not supplied and graph metadata has no capacity"
            )
        capacity = routing_graph.graph["capacity"]
    capacity = _finite_nonnegative(capacity, "capacity")

    if max_vehicles is None:
        if "max_vehicles" not in routing_graph.graph:
            raise ValueError(
                "max_vehicles was not supplied and graph metadata has no max_vehicles"
            )
        max_vehicles = routing_graph.graph["max_vehicles"]
    max_vehicles = _vehicle_count(max_vehicles)

    if max_route_distance is None:
        max_route_distance = routing_graph.graph.get(
            "greedy_max_distance",
            routing_graph.graph.get("max_distance", math.inf),
        )
    try:
        distance_limit = float(max_route_distance)
    except (TypeError, ValueError) as error:
        raise ValueError("max_route_distance must be numeric") from error
    if math.isnan(distance_limit) or distance_limit < 0:
        raise ValueError("max_route_distance must be nonnegative")

    for customer in customers:
        if demands[customer] > capacity + EPS:
            raise ValueError(
                f"customer {customer!r} demand {demands[customer]:g} exceeds "
                f"vehicle capacity {capacity:g}"
            )
    total_demand = sum(demands.values())
    fleet_capacity = capacity * max_vehicles
    if total_demand > fleet_capacity + EPS:
        raise ValueError(
            f"total customer demand {total_demand:g} exceeds fleet capacity "
            f"{fleet_capacity:g} ({max_vehicles} vehicles * {capacity:g})"
        )

    edge_costs = {}
    for first, second, data in routing_graph.edges(data=True):
        if weight not in data:
            raise ValueError(f"edge ({first!r}, {second!r}) is missing {weight!r}")
        cost = _finite_nonnegative(
            data[weight], f"{weight!r} for edge ({first!r}, {second!r})"
        )
        edge_costs[first, second] = cost
        if not routing_graph.is_directed():
            edge_costs[second, first] = cost

    required_pairs = []
    for first in customers:
        for second in customers:
            if first != second and (first, second) not in edge_costs:
                required_pairs.append((first, second))
    for depot in depots:
        for customer in customers:
            for pair in ((depot, customer), (customer, depot)):
                if pair not in edge_costs:
                    required_pairs.append(pair)
    if required_pairs:
        preview = ", ".join(repr(pair) for pair in required_pairs[:5])
        suffix = " ..." if len(required_pairs) > 5 else ""
        raise ValueError(f"routing graph is missing required edge(s): {preview}{suffix}")

    customer_order = sorted(
        customers, key=lambda customer: (-demands[customer], node_index[customer])
    )
    routes = []
    failed_states = set()
    states_examined = 0
    search_limit_hit = False

    def insertion_options(customer):
        options = []
        demand = demands[customer]
        for route_index, route in enumerate(routes):
            if route["load"] + demand > capacity + EPS:
                continue
            path = route["path"]
            for position in range(1, len(path)):
                previous, following = path[position - 1], path[position]
                delta = (
                    edge_costs[previous, customer]
                    + edge_costs[customer, following]
                    - edge_costs[previous, following]
                )
                if route["cost"] + delta <= distance_limit + EPS:
                    options.append(
                        (delta, route_index, position, node_index[route["depot"]])
                    )
        options.sort()
        return options

    def new_route_options(customer):
        if len(routes) >= max_vehicles:
            return []
        options = []
        for depot in depots:
            cost = edge_costs[depot, customer] + edge_costs[customer, depot]
            if cost <= distance_limit + EPS:
                options.append((cost, node_index[depot], depot))
        options.sort(key=lambda option: (option[0], option[1]))
        return options

    def search(position):
        nonlocal states_examined, search_limit_hit
        if position == len(customer_order):
            return True
        if states_examined >= MAX_SEARCH_STATES:
            search_limit_hit = True
            return False

        signature = (
            position,
            tuple(
                (route["depot"], tuple(route["path"][1:-1])) for route in routes
            ),
        )
        if signature in failed_states:
            return False
        states_examined += 1
        customer = customer_order[position]

        # Existing-route insertions are the greedy choices. New routes are
        # retained as lower-priority repair branches even when insertion is
        # possible, so backtracking can undo overly eager consolidation.
        for _, route_index, insertion, _ in insertion_options(customer):
            route = routes[route_index]
            old_cost = route["cost"]
            previous, following = route["path"][insertion - 1 : insertion + 1]
            delta = (
                edge_costs[previous, customer]
                + edge_costs[customer, following]
                - edge_costs[previous, following]
            )
            route["path"].insert(insertion, customer)
            route["load"] += demands[customer]
            route["cost"] += delta
            if search(position + 1):
                return True
            route["path"].pop(insertion)
            route["load"] -= demands[customer]
            route["cost"] = old_cost

        for cost, _, depot in new_route_options(customer):
            routes.append(
                {
                    "depot": depot,
                    "path": [depot, customer, depot],
                    "load": demands[customer],
                    "cost": cost,
                }
            )
            if search(position + 1):
                return True
            routes.pop()

        failed_states.add(signature)
        return False

    original_recursion_limit = sys.getrecursionlimit()
    required_recursion_limit = 2 * len(customer_order) + 100
    recursion_limit_changed = required_recursion_limit > original_recursion_limit
    if recursion_limit_changed:
        sys.setrecursionlimit(required_recursion_limit)
    try:
        search_succeeded = search(0)
    finally:
        if recursion_limit_changed:
            sys.setrecursionlimit(original_recursion_limit)

    if not search_succeeded:
        detail = (
            f" after examining the bounded limit of {MAX_SEARCH_STATES} states"
            if search_limit_hit
            else " after deterministic insertion and backtracking"
        )
        raise ValueError(
            "could not construct a feasible route set within the vehicle, "
            f"capacity, edge, and distance constraints{detail}"
        )

    route_paths = [list(route["path"]) for route in routes]
    route_costs = [route["cost"] for route in routes]
    route_incidence = [
        {
            customer: int(customer in route["path"][1:-1])
            for customer in customers
        }
        for route in routes
    ]
    validate_closed_routes(route_paths, len(route_incidence))
    if any(
        sum(row[customer] for row in route_incidence) != 1
        for customer in customers
    ):
        raise RuntimeError(
            "internal error: constructed routes do not cover customers once"
        )
    return GreedyRouteSet(route_paths, route_incidence, route_costs)
