import unittest

import networkx as nx

from dynamic_programming import identify_nodes, price_routes


def small_graph():
    graph = nx.Graph(capacity=5, max_distance=20)
    for node, kind, demand in (
        ("d0", "depot", 0), ("d1", "depot", 0),
        ("a", "customer", 2), ("b", "customer", 3),
        ("too_big", "customer", 6),
    ):
        graph.add_node(node, node_type=kind, demand=demand)
    weights = {
        ("d0", "a"): 2, ("d0", "b"): 4, ("d0", "too_big"): 1,
        ("d1", "a"): 7, ("d1", "b"): 2, ("d1", "too_big"): 1,
        ("a", "b"): 1, ("a", "too_big"): 1, ("b", "too_big"): 1,
    }
    graph.add_weighted_edges_from((a, b, w) for (a, b), w in weights.items())
    return graph


class PricingTests(unittest.TestCase):
    def test_identifies_roles(self):
        customers, depots = identify_nodes(small_graph())
        self.assertEqual(customers, ("a", "b", "too_big"))
        self.assertEqual(depots, ("d0", "d1"))

    def test_routes_are_closed_feasible_and_reduced_costed(self):
        duals = {"a": 5, "b": 5, "too_big": 100}
        result = price_routes(small_graph(), duals)
        self.assertTrue(result.exhausted)
        self.assertGreater(result.labels_dominated, 0)
        for route in result.routes:
            self.assertEqual(route.path[0], route.path[-1])
            self.assertLessEqual(route.load, 5)
            self.assertNotIn("too_big", route.customers)
            self.assertAlmostEqual(
                route.reduced_cost,
                route.true_cost - sum(duals[c] for c in route.customers),
            )
        self.assertEqual(result.routes[0].path, ("d0", "a", "b", "d0"))
        self.assertEqual(result.routes[0].reduced_cost, -3)

    def test_fleet_dual_is_applied_once(self):
        result = price_routes(
            small_graph(), {"a": 0, "b": 0, "too_big": 0},
            fleet_dual=10, max_routes=1,
        )
        self.assertEqual(result.routes[0].path, ("d0", "a", "d0"))
        self.assertEqual(result.routes[0].reduced_cost, -6)

    def test_label_cap_is_graceful(self):
        result = price_routes(
            small_graph(), {"a": 5, "b": 5, "too_big": 100}, max_labels=2,
        )
        self.assertFalse(result.exhausted)
        self.assertEqual(result.labels_created, 2)

    def test_distance_limit(self):
        result = price_routes(
            small_graph(), {"a": 100, "b": 100, "too_big": 100},
            max_route_distance=3,
        )
        self.assertEqual(result.routes, [])


if __name__ == "__main__":
    unittest.main()
