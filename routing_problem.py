"""Construction of the example United States routing graph."""

from __future__ import annotations

import math
import random

import networkx as nx

from routing_graphs import (
    customer_count,
    depot_count,
    max_distance,
    greedy_max_distance,
    number_of_trucks,
    truck_capacity,
)

seed = 123
DEMAND_SEED = seed

# A deliberately coarse polygon for the contiguous United States. Coordinates
# are (longitude, latitude), matching the ``pos`` node attribute.
CONTIGUOUS_US_OUTLINE = (
    (-124.8, 48.8),
    (-124.2, 42.0),
    (-117.1, 32.5),
    (-111.0, 31.3),
    (-106.5, 31.8),
    (-103.0, 29.8),
    (-97.0, 25.8),
    (-82.0, 24.5),
    (-80.0, 26.5),
    (-80.0, 32.0),
    (-75.0, 35.0),
    (-74.0, 40.5),
    (-67.0, 44.8),
    (-69.0, 47.5),
    (-82.0, 45.0),
    (-89.0, 47.0),
    (-95.0, 49.0),
)

DEPOTS = (
    ("Seattle", (-122.3321, 47.6062)),
    ("Los Angeles", (-118.2437, 34.0522)),
    ("Dallas", (-96.7970, 32.7767)),
    ("Chicago", (-87.6298, 41.8781)),
    ("New York", (-74.0060, 40.7128)),
)


def _point_in_polygon(point: tuple[float, float]) -> bool:
    """Return whether *point* lies inside the configured US outline."""
    x, y = point
    inside = False
    previous_x, previous_y = CONTIGUOUS_US_OUTLINE[-1]

    for current_x, current_y in CONTIGUOUS_US_OUTLINE:
        crosses_y = (current_y > y) != (previous_y > y)
        if crosses_y:
            boundary_x = (previous_x - current_x) * (y - current_y) / (
                previous_y - current_y
            ) + current_x
            if x < boundary_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y

    return inside


def _sample_customer_positions(
    rng: random.Random, count: int
) -> list[tuple[float, float]]:
    """Sample *count* positions within ``CONTIGUOUS_US_OUTLINE``."""
    longitudes, latitudes = zip(*CONTIGUOUS_US_OUTLINE)
    bounds = (min(longitudes), max(longitudes), min(latitudes), max(latitudes))
    minimum_longitude, maximum_longitude, minimum_latitude, maximum_latitude = bounds

    positions = []
    while len(positions) < count:
        candidate = (
            rng.uniform(minimum_longitude, maximum_longitude),
            rng.uniform(minimum_latitude, maximum_latitude),
        )
        if _point_in_polygon(candidate):
            positions.append(candidate)
    return positions


def build_routing_graph(seed: int = 42) -> nx.Graph:
    """Build and return a reproducible complete routing graph.

    Customers use node IDs ``0`` through ``customer_count - 1``. Depot IDs
    immediately follow the customer IDs. Edge weights use TSPLIB/Hexaly
    ``EUC_2D`` rounding on the illustrative longitude/latitude coordinates.
    """
    if depot_count != len(DEPOTS):
        raise ValueError(
            f"routing_graphs.depot_count is {depot_count}, but {len(DEPOTS)} "
            "fixed depot locations are configured"
        )

    graph = nx.Graph(
        customer_count=customer_count,
        depot_count=depot_count,
        max_vehicles=number_of_trucks,
        capacity=truck_capacity,
        max_distance=max_distance,
        greedy_max_distance=greedy_max_distance,
    )

    rng = random.Random(seed)
    demand_rng = random.Random(DEMAND_SEED)
    for customer_id, position in enumerate(
        _sample_customer_positions(rng, customer_count)
    ):
        graph.add_node(
            customer_id,
            node_type="customer",
            pos=position,
            demand=demand_rng.randint(1, 100),
        )

    for offset, (name, position) in enumerate(DEPOTS):
        graph.add_node(
            customer_count + offset,
            node_type="depot",
            pos=position,
            name=name,
            demand=0,
        )

    nodes = list(graph.nodes(data="pos"))
    for index, (first_id, (first_x, first_y)) in enumerate(nodes):
        for second_id, (second_x, second_y) in nodes[index + 1 :]:
            distance = math.hypot(first_x - second_x, first_y - second_y)
            graph.add_edge(first_id, second_id, weight=math.floor(distance + 0.5))

    return graph

