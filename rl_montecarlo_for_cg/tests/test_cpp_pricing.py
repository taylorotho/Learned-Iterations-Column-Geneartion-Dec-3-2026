"""Regression tests for C++ ESPPRC route selection."""

import pytest

nx = pytest.importorskip("networkx")

from cpp_pricing import price_routes_cpp


def small_graph():
    graph = nx.Graph(capacity=5, max_distance=20)
    for node, kind, demand in (
        ("d0", "depot", 0),
        ("d1", "depot", 0),
        ("a", "customer", 2),
        ("b", "customer", 3),
        ("too_big", "customer", 6),
    ):
        graph.add_node(node, node_type=kind, demand=demand)
    weights = {
        ("d0", "a"): 2,
        ("d0", "b"): 4,
        ("d0", "too_big"): 1,
        ("d1", "a"): 7,
        ("d1", "b"): 2,
        ("d1", "too_big"): 1,
        ("a", "b"): 1,
        ("a", "too_big"): 1,
        ("b", "too_big"): 1,
    }
    graph.add_weighted_edges_from(
        (first, second, weight)
        for (first, second), weight in weights.items()
    )
    return graph


def test_returned_routes_span_all_negative_reduced_costs():
    result = price_routes_cpp(
        small_graph(),
        {"a": 10, "b": 10, "too_big": 100},
        max_routes=3,
        max_labels=10_000,
    )

    assert result.negative_route_count == 5
    assert [route.reduced_cost for route in result.routes] == [-13, -6, -2]

def test_none_max_labels_runs_without_a_label_count_cutoff():
    result = price_routes_cpp(
        small_graph(),
        {"a": 10, "b": 10, "too_big": 100},
        max_routes=3,
        max_labels=None,
    )

    assert result.negative_route_count == 5
    assert [route.reduced_cost for route in result.routes] == [-13, -6, -2]
