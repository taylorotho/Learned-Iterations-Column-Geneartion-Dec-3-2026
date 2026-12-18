"""NetworkX-to-C++ adapter for ESPPRC route pricing."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import subprocess
import tempfile

from dynamic_programming import PricedRoute, PricingResult, identify_nodes
from routing_graphs import max_distance as default_max_distance
from routing_graphs import truck_capacity as default_capacity

_SOURCE = Path(__file__).with_name("esprc.cpp")


def _ensure_executable():
    """Compile once per source version, caching the executable in /tmp."""
    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    executable = Path(tempfile.gettempdir()) / (
        f"cvrp_esprc_{os.getuid()}_{digest}"
    )
    if executable.is_file() and os.access(executable, os.X_OK):
        return executable
    temporary = executable.with_name(f"{executable.name}.{os.getpid()}.tmp")
    command = [
        os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-DNDEBUG",
        str(_SOURCE), "-o", str(temporary),
    ]
    try:
        compilation = subprocess.run(command, text=True, capture_output=True)
    except OSError as error:
        raise RuntimeError("C++ ESPPRC requires a C++17 compiler") from error
    if compilation.returncode:
        details = (compilation.stderr or compilation.stdout).strip()
        raise RuntimeError(f"failed to compile C++ ESPPRC:\n{details}")
    temporary.chmod(0o700)
    os.replace(temporary, executable)
    return executable


def price_routes_cpp(
    routing_graph,
    dual_prices,
    *,
    capacity=None,
    fleet_dual=0.0,
    reduced_cost_threshold=-1e-6,
    max_routes=10,
    max_labels=1_000_000,
    time_limit_seconds=None,
    max_route_distance=None,
    weight="weight",
    verbose=False,
    progress_interval=25_000,
):
    """Run the C++ labeler and return dynamic_programming.PricingResult."""
    if max_routes < 0 or (max_labels is not None and max_labels < 1):
        raise ValueError(
            "max_routes must be nonnegative and max_labels positive or None"
        )
    if progress_interval < 1:
        raise ValueError("progress_interval must be positive")
    if time_limit_seconds is not None and time_limit_seconds < 0:
        raise ValueError("time_limit_seconds must be nonnegative")
    if routing_graph.is_multigraph():
        raise TypeError("MultiGraph inputs are not supported")

    customers, depots = identify_nodes(routing_graph)
    nodes = (*customers, *depots)
    indices = {node: index for index, node in enumerate(nodes)}
    capacity = float(
        capacity if capacity is not None
        else routing_graph.graph.get("capacity", default_capacity)
    )
    distance_limit = float(
        max_route_distance if max_route_distance is not None
        else routing_graph.graph.get("max_distance", default_max_distance)
    )
    fleet_dual = float(fleet_dual)
    if not math.isfinite(capacity) or capacity < 0:
        raise ValueError("capacity must be finite and nonnegative")
    if math.isnan(distance_limit) or distance_limit < 0:
        raise ValueError("max_route_distance must be nonnegative")
    if not math.isfinite(fleet_dual):
        raise ValueError("fleet_dual must be finite")

    demands, duals = [], []
    for customer in customers:
        demand = float(routing_graph.nodes[customer].get("demand", 0))
        if not math.isfinite(demand) or demand < 0:
            raise ValueError(f"invalid demand for customer {customer!r}")
        try:
            dual = float(dual_prices[customer])
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"missing dual for customer {customer!r}") from error
        if not math.isfinite(dual):
            raise ValueError(f"invalid dual for customer {customer!r}")
        demands.append(demand)
        duals.append(dual)

    arcs = []
    for first, second, data in routing_graph.edges(data=True):
        if weight not in data:
            raise ValueError(f"edge {(first, second)!r} has no {weight!r} weight")
        cost = float(data[weight])
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("travel weights must be finite and nonnegative")
        arcs.append((indices[first], indices[second], cost))
        if not routing_graph.is_directed():
            arcs.append((indices[second], indices[first], cost))

    # Use numeric sentinels because parsing textual infinity is not portable.
    max_labels_wire = (1 << 63) - 1 if max_labels is None else max_labels
    time_wire = -1.0 if time_limit_seconds is None else time_limit_seconds
    distance_wire = distance_limit if math.isfinite(distance_limit) else 1e300
    header = (
        len(customers), len(depots), len(arcs), capacity, fleet_dual,
        reduced_cost_threshold, max_routes, max_labels_wire, time_wire, distance_wire,
        int(verbose), progress_interval,
    )
    lines = [
        " ".join(map(str, header)),
        " ".join(map(repr, demands)),
        " ".join(map(repr, duals)),
    ]
    lines.extend(f"{u} {v} {cost!r}" for u, v, cost in arcs)
    process = subprocess.run(
        [str(_ensure_executable())], input="\n".join(lines) + "\n",
        text=True, stdout=subprocess.PIPE,
        stderr=None if verbose else subprocess.PIPE,
    )
    if process.returncode:
        details = (process.stderr or process.stdout).strip()
        raise RuntimeError(f"C++ ESPPRC pricing failed: {details}")

    output = process.stdout.splitlines()
    summary = output[0].split() if output else []
    if len(summary) != 7 or summary[0] != "SUMMARY":
        raise RuntimeError("C++ ESPPRC returned an invalid summary")
    exhausted = bool(int(summary[1]))
    labels_created, labels_dominated = int(summary[2]), int(summary[3])
    elapsed_seconds = float(summary[4])
    negative_count, returned_count = int(summary[5]), int(summary[6])
    if len(output) != returned_count + 1:
        raise RuntimeError("C++ ESPPRC returned an inconsistent route count")

    routes = []
    for record in output[1:]:
        fields = record.split()
        if len(fields) < 6 or fields[0] != "ROUTE":
            raise RuntimeError("C++ ESPPRC returned an invalid route")
        reduced_cost, true_cost = float(fields[1]), float(fields[2])
        depot_index, load, count = int(fields[3]), float(fields[4]), int(fields[5])
        customer_indices = tuple(map(int, fields[6:]))
        if count != len(customer_indices):
            raise RuntimeError("C++ ESPPRC returned an invalid route length")
        if not len(customers) <= depot_index < len(nodes):
            raise RuntimeError("C++ ESPPRC returned an invalid depot")
        if any(index < 0 or index >= len(customers) for index in customer_indices):
            raise RuntimeError("C++ ESPPRC returned an invalid customer")
        depot = nodes[depot_index]
        route_customers = tuple(nodes[index] for index in customer_indices)
        routes.append(PricedRoute(
            (depot, *route_customers, depot), route_customers, depot, load,
            true_cost, reduced_cost,
        ))

    return PricingResult(
        routes, customers, depots, labels_created, labels_dominated, exhausted,
        elapsed_seconds, negative_count,
    )


class CppESPPRCSolver:
    """Reusable C++ pricing wrapper matching ESPPRCSolver's interface."""
    def __init__(self, routing_graph):
        self.routing_graph = routing_graph

    def solve(self, dual_prices, **kwargs):
        return price_routes_cpp(self.routing_graph, dual_prices, **kwargs)
