"""Greedy feasible-solution construction for the route master problem."""

import json


def validate_closed_routes(route_paths, expected_routes):
    """Validate that every route returns to the depot where it started."""
    if len(route_paths) != expected_routes:
        raise ValueError(
            "route_paths must contain one path for each route column"
        )

    for route, path in enumerate(route_paths):
        if len(path) < 2:
            raise ValueError(
                f"route {route} must contain a starting and ending depot"
            )
        if path[0] != path[-1]:
            raise ValueError(
                f"route {route} does not return home: it starts at "
                f"{path[0]!r} and ends at {path[-1]!r}"
            )


def build_greedy_solution(
    route_incidence,
    route_costs,
    customers,
    max_vehicles,
    route_paths=None,
    output_file="greedy_solution.json",
):
    """Return a greedy feasible set of route indices.

    Routes are tried in increasing cost-per-customer order. A route can
    only be selected when it is disjoint from the routes already selected,
    which enforces the master's equality coverage constraints. If a
    greedy choice reaches a dead end, the search backtracks and tries the
    next-best route. Thus the first solution found is greedy, while
    feasibility is guaranteed whenever the route pool contains an exact
    cover using at most ``max_vehicles`` routes.

    This is a feasible-solution heuristic, not an optimality algorithm.
    Successful solutions are also written to ``output_file`` as JSON.
    """
    customers = list(customers)
    if len(customers) != len(set(customers)):
        raise ValueError("customers must not contain duplicates")
    if max_vehicles < 0:
        raise ValueError("max_vehicles must be nonnegative")

    num_routes = len(route_incidence)
    if route_paths is not None:
        validate_closed_routes(route_paths, num_routes)
    if len(route_costs) != num_routes:
        raise ValueError(
            "route_incidence and route_costs must have the same length"
        )

    customer_position = {
        customer: position for position, customer in enumerate(customers)
    }
    route_masks = []
    route_sizes = []
    routes_by_customer = {customer: [] for customer in customers}

    for route in range(num_routes):
        mask = 0
        for customer in customers:
            incidence = route_incidence[route][customer]
            if incidence not in (0, 1, False, True):
                raise ValueError(
                    "route incidence must be binary; "
                    f"route {route}, customer {customer!r} has {incidence!r}"
                )
            if incidence:
                mask |= 1 << customer_position[customer]
                routes_by_customer[customer].append(route)
        route_masks.append(mask)
        route_sizes.append(mask.bit_count())

    missing = [
        customer
        for customer, routes in routes_by_customer.items()
        if not routes
    ]
    if missing:
        raise ValueError(f"no route covers customer(s): {missing}")

    all_customers = (1 << len(customers)) - 1
    failed_states = set()

    def search(covered, selected):
        if covered == all_customers:
            return selected
        if len(selected) == max_vehicles:
            return None

        state = (covered, len(selected))
        if state in failed_states:
            return None

        # Branch on the hardest uncovered customer first. This avoids
        # wasting greedy choices on customers with many alternatives.
        compatible_by_customer = []
        for customer in customers:
            customer_bit = 1 << customer_position[customer]
            if covered & customer_bit:
                continue
            compatible = [
                route
                for route in routes_by_customer[customer]
                if route_masks[route] & covered == 0
            ]
            if not compatible:
                failed_states.add(state)
                return None
            compatible_by_customer.append((len(compatible), compatible))

        _, candidates = min(compatible_by_customer, key=lambda item: item[0])
        candidates.sort(
            key=lambda route: (
                route_costs[route] / route_sizes[route],
                route_costs[route],
                -route_sizes[route],
                route,
            )
        )

        for route in candidates:
            solution = search(
                covered | route_masks[route], selected + (route,)
            )
            if solution is not None:
                return solution

        failed_states.add(state)
        return None

    solution = search(0, ())
    if solution is None:
        raise ValueError(
            "the supplied routes contain no exact customer cover using "
            f"at most {max_vehicles} vehicles"
        )
    answer = {
        "selected_route_indices": list(solution),
        "total_cost": sum(route_costs[route] for route in solution),
    }
    if route_paths is not None:
        answer["selected_route_paths"] = [
            route_paths[route] for route in solution
        ]
    with open(output_file, "w", encoding="utf-8") as answer_file:
        json.dump(answer, answer_file, indent=2, default=str)
        answer_file.write("\n")

    return solution
