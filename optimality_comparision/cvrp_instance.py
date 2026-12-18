"""Shared CVRP instance and solution utilities for the solver comparison."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable

import networkx as nx


@dataclass(frozen=True)
class SolutionMetrics:
    objective: float
    route_count: int
    duplicate_visits: int
    covered_customers: int


def customers(graph: nx.Graph) -> list[int]:
    return [n for n, data in graph.nodes(data=True) if data.get("node_type") == "customer"]


def depots(graph: nx.Graph) -> list[int]:
    return [n for n, data in graph.nodes(data=True) if data.get("node_type") == "depot"]


def route_cost(graph: nx.Graph, route: Iterable[int], weight: str = "weight") -> float:
    path = tuple(route)
    return sum(float(graph[u][v][weight]) for u, v in zip(path, path[1:]))


def validate_set_cover_solution(
    graph: nx.Graph,
    routes: Iterable[Iterable[int]],
    *,
    expected_objective: float | None = None,
    weight: str = "weight",
) -> SolutionMetrics:
    """Validate the same set-covering CVRP represented by the learned master."""
    route_tuple = tuple(tuple(route) for route in routes)
    customer_ids = set(customers(graph))
    depot_ids = set(depots(graph))
    capacity = float(graph.graph["capacity"])
    max_vehicles = int(graph.graph["max_vehicles"])
    max_distance = graph.graph.get("max_distance")
    coverage = {customer: 0 for customer in customer_ids}
    objective = 0.0

    if len(route_tuple) > max_vehicles:
        raise ValueError(f"solution uses {len(route_tuple)} routes; limit is {max_vehicles}")
    for route_index, route in enumerate(route_tuple):
        if len(route) < 3 or route[0] != route[-1] or route[0] not in depot_ids:
            raise ValueError(f"route {route_index} is not closed at a depot: {route!r}")
        visits = route[1:-1]
        if any(node not in customer_ids for node in visits):
            raise ValueError(f"route {route_index} contains a non-customer stop")
        if len(visits) != len(set(visits)):
            raise ValueError(f"route {route_index} repeats a customer internally")
        load = sum(float(graph.nodes[node]["demand"]) for node in visits)
        if load > capacity + 1e-6:
            raise ValueError(f"route {route_index} load {load} exceeds capacity {capacity}")
        cost = route_cost(graph, route, weight)
        if max_distance is not None and cost > float(max_distance) + 1e-6:
            raise ValueError(
                f"route {route_index} cost {cost} exceeds max distance {max_distance}"
            )
        objective += cost
        for customer in visits:
            coverage[customer] += 1

    missing = [customer for customer, count in coverage.items() if count == 0]
    if missing:
        raise ValueError(f"solution does not cover customers: {missing[:10]}")
    if expected_objective is not None and not math.isclose(
        objective, float(expected_objective), rel_tol=1e-9, abs_tol=1e-6
    ):
        raise ValueError(
            f"reported objective {expected_objective} differs from route cost {objective}"
        )
    duplicate_visits = sum(max(0, count - 1) for count in coverage.values())
    return SolutionMetrics(objective, len(route_tuple), duplicate_visits, len(coverage))


def graph_to_dict(graph: nx.Graph, seed: int) -> dict:
    node_ids = list(graph.nodes)
    return {
        "seed": seed,
        "graph": dict(graph.graph),
        "nodes": [
            {"id": node, **dict(graph.nodes[node])}
            for node in node_ids
        ],
        "node_order": node_ids,
        "distance_matrix": [
            [0 if first == second else graph[first][second]["weight"] for second in node_ids]
            for first in node_ids
        ],
    }


def graph_from_dict(data: dict) -> nx.Graph:
    graph = nx.Graph(**data["graph"])
    for node_data in data["nodes"]:
        attributes = dict(node_data)
        node_id = attributes.pop("id")
        if "pos" in attributes:
            attributes["pos"] = tuple(attributes["pos"])
        graph.add_node(node_id, **attributes)
    node_ids = data["node_order"]
    matrix = data["distance_matrix"]
    for row, first in enumerate(node_ids):
        for column in range(row + 1, len(node_ids)):
            graph.add_edge(first, node_ids[column], weight=matrix[row][column])
    return graph


def save_instance(graph: nx.Graph, seed: int, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(graph_to_dict(graph, seed), indent=2) + "\n")
    return path


def load_instance(path: Path) -> tuple[int, nx.Graph]:
    data = json.loads(path.read_text())
    return int(data["seed"]), graph_from_dict(data)
