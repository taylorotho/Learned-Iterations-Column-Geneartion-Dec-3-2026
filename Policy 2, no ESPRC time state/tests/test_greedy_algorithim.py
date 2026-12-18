import math
import sys
import unittest

import networkx as nx

from greedy_algorithim import build_greedy_routes


def complete_graph(
    customers, depots=("d0",), *, capacity=10, vehicles=2, weight=1
):
    graph = nx.Graph(capacity=capacity, max_vehicles=vehicles)
    for depot in depots:
        graph.add_node(depot, node_type="depot", demand=0)
    for customer, demand in customers:
        graph.add_node(customer, node_type="customer", demand=demand)
    nodes = list(graph)
    for index, first in enumerate(nodes):
        for second in nodes[index + 1 :]:
            graph.add_edge(first, second, weight=weight)
    return graph


class GreedyRouteTests(unittest.TestCase):
    def test_single_depot_alignment_capacity_and_exact_coverage(self):
        graph = complete_graph((("a", 4), ("b", 3), ("c", 2)))
        paths, incidence, costs = build_greedy_routes(graph)
        self.assertEqual(len(paths), len(incidence))
        self.assertEqual(len(paths), len(costs))
        for customer in ("a", "b", "c"):
            self.assertEqual(sum(row[customer] for row in incidence), 1)
        for path, cost in zip(paths, costs):
            self.assertEqual(path[0], path[-1])
            self.assertEqual(cost, len(path) - 1)
            load = sum(graph.nodes[node]["demand"] for node in path[1:-1])
            self.assertLessEqual(load, 10)

    def test_multi_depot_uses_cheapest_home_and_no_foreign_depot(self):
        graph = complete_graph(
            (("a", 1), ("b", 1)), ("west", "east"), vehicles=2
        )
        graph["west"]["a"]["weight"] = 1
        graph["east"]["a"]["weight"] = 8
        graph["west"]["b"]["weight"] = 8
        graph["east"]["b"]["weight"] = 1
        graph["a"]["b"]["weight"] = 20
        result = build_greedy_routes(graph, max_route_distance=5)
        self.assertEqual(
            result.route_paths,
            [["west", "a", "west"], ["east", "b", "east"]],
        )
        for path in result.route_paths:
            self.assertFalse(set(path[1:-1]) & {"west", "east"})

    def test_deterministic(self):
        graph = complete_graph((("a", 2), ("b", 2), ("c", 2)))
        self.assertEqual(build_greedy_routes(graph), build_greedy_routes(graph))

    def test_distance_limit_is_enforced(self):
        graph = complete_graph((("a", 1),), weight=5)
        with self.assertRaisesRegex(ValueError, "could not construct"):
            build_greedy_routes(graph, max_route_distance=9)

    def test_individual_demand_exceeds_capacity(self):
        graph = complete_graph((("a", 11),), capacity=10)
        with self.assertRaisesRegex(ValueError, "exceeds vehicle capacity"):
            build_greedy_routes(graph)

    def test_total_demand_exceeds_fleet_capacity(self):
        graph = complete_graph((("a", 6), ("b", 5)), capacity=10, vehicles=1)
        with self.assertRaisesRegex(ValueError, "exceeds fleet capacity"):
            build_greedy_routes(graph)

    def test_backtracking_repairs_greedy_capacity_choice(self):
        graph = complete_graph(
            (
                ("six", 6),
                ("five", 5),
                ("three", 3),
                ("two1", 2),
                ("two2", 2),
                ("two3", 2),
            ),
            capacity=10,
            vehicles=2,
        )
        result = build_greedy_routes(graph)
        loads = [
            sum(graph.nodes[node]["demand"] for node in path[1:-1])
            for path in result.route_paths
        ]
        self.assertEqual(loads, [10, 10])
        three_route = next(
            path for path in result.route_paths if "three" in path
        )
        self.assertIn("five", three_route)

    def test_explicit_arguments_override_metadata(self):
        graph = complete_graph((("a", 2),), capacity=1, vehicles=0)
        result = build_greedy_routes(graph, capacity=2, max_vehicles=1)
        self.assertEqual(result.route_paths, [["d0", "a", "d0"]])
    def test_greedy_distance_metadata_can_be_relaxed_separately(self):
        graph = complete_graph((("a", 1),), capacity=1, vehicles=1, weight=2)
        graph.graph["max_distance"] = 3
        graph.graph["greedy_max_distance"] = 4
        result = build_greedy_routes(graph)
        self.assertEqual(result.route_paths, [["d0", "a", "d0"]])



    def test_search_scales_past_the_python_recursion_limit(self):
        customers = tuple((f"c{index}", 1) for index in range(150))
        graph = complete_graph(customers, capacity=150, vehicles=1)
        original_limit = sys.getrecursionlimit()
        try:
            sys.setrecursionlimit(100)
            result = build_greedy_routes(graph)
            self.assertEqual(sys.getrecursionlimit(), 100)
        finally:
            sys.setrecursionlimit(original_limit)
        self.assertEqual(len(result.route_paths[0]) - 2, 150)

    def test_invalid_and_missing_attributes(self):
        cases = []
        graph = complete_graph((("a", 1),))
        del graph.graph["capacity"]
        cases.append((graph, "capacity"))
        graph = complete_graph((("a", 1),))
        graph.nodes["a"]["demand"] = -1
        cases.append((graph, "demand"))
        graph = complete_graph((("a", 1),))
        graph["d0"]["a"]["weight"] = math.nan
        cases.append((graph, "weight"))
        graph = complete_graph((("a", 1),))
        graph.remove_edge("d0", "a")
        cases.append((graph, "missing required edge"))
        graph = complete_graph((("a", 1),))
        graph.nodes["a"]["node_type"] = "stop"
        cases.append((graph, "node_type"))
        for invalid_graph, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    build_greedy_routes(invalid_graph)


if __name__ == "__main__":
    unittest.main()
