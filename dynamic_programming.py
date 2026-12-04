"""Dominance-based dynamic programming for CVRP route pricing."""

from __future__ import annotations

import heapq
import itertools
import math
import time
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass

import networkx as nx

from routing_graphs import max_distance as default_max_distance
from routing_graphs import truck_capacity as default_capacity

EPS = 1e-9


@dataclass(frozen=True)
class PricedRoute:
    """An elementary, closed, capacity-feasible route."""

    path: tuple[Hashable, ...]
    customers: tuple[Hashable, ...]
    depot: Hashable
    load: float
    true_cost: float
    reduced_cost: float


@dataclass(frozen=True)
class PricingResult:
    """Routes and search statistics returned by one pricing call."""

    routes: list[PricedRoute]
    customer_ids: tuple[Hashable, ...]
    depot_ids: tuple[Hashable, ...]
    labels_created: int
    labels_dominated: int
    exhausted: bool
    elapsed_seconds: float
    negative_route_count: int


@dataclass(slots=True)
class _Label:
    depot: Hashable
    node: Hashable
    parent: int | None
    mask: int
    load: float
    distance: float
    reduced_cost: float
    active: bool = True


def identify_nodes(graph: nx.Graph):
    """Return ``(customer_ids, depot_ids)`` in graph insertion order."""
    customers, depots = [], []
    for node, data in graph.nodes(data=True):
        if data.get("node_type") == "customer":
            customers.append(node)
        elif data.get("node_type") == "depot":
            depots.append(node)
        else:
            raise ValueError(
                f"node {node!r} must have node_type='customer' or 'depot'"
            )
    if not customers or not depots:
        raise ValueError("routing graph must contain customers and depots")
    return tuple(customers), tuple(depots)


def _dominates(a: _Label, b: _Label, ia: int, ib: int) -> bool:
    """Return whether label ``a`` dominates label ``b``.

    A subset mask gives ``a`` every continuation available to ``b``. Reduced
    cost, capacity load, and traveled distance must each be no worse. Exact
    ties are resolved by insertion order.
    """
    if a.depot != b.depot or a.node != b.node or a.mask & b.mask != a.mask:
        return False
    weak = (
        a.reduced_cost <= b.reduced_cost + EPS
        and a.load <= b.load + EPS
        and a.distance <= b.distance + EPS
    )
    strict = (
        a.reduced_cost < b.reduced_cost - EPS
        or a.load < b.load - EPS
        or a.distance < b.distance - EPS
        or a.mask != b.mask
    )
    return weak and (strict or ia < ib)


def price_routes(
    routing_graph: nx.Graph,
    dual_prices: Mapping[Hashable, float] | Sequence[float],
    *,
    capacity: float | None = None,
    fleet_dual: float = 0.0,
    reduced_cost_threshold: float = -1e-6,
    max_routes: int = 10,
    max_labels: int = 2_000_000,
    time_limit_seconds: float | None = None,
    max_route_distance: float | None = None,
    weight: str = "weight",
    verbose: bool = False,
    progress_interval: int = 25_000,
) -> PricingResult:
    """Run best-first ESPPRC labeling independently from every depot.

    Routes start and end at the same depot. Reduced cost is
    ``travel_cost - sum(customer_duals) - fleet_dual``. Explicit capacity and
    distance arguments override graph metadata, which overrides defaults in
    :mod:`routing_graphs`.
    """
    started = time.perf_counter()
    if max_routes < 0 or max_labels < 1:
        raise ValueError("max_routes must be nonnegative and max_labels positive")
    if progress_interval < 1:
        raise ValueError("progress_interval must be positive")
    if time_limit_seconds is not None and time_limit_seconds < 0:
        raise ValueError("time_limit_seconds must be nonnegative")
    if routing_graph.is_multigraph():
        raise TypeError("MultiGraph inputs are not supported")
    customers, depots = identify_nodes(routing_graph)

    def log(message):
        if verbose:
            elapsed = time.perf_counter() - started
            print(f"[Routing {elapsed:8.2f}s] {message}", flush=True)

    capacity = float(capacity if capacity is not None else
                     routing_graph.graph.get("capacity", default_capacity))
    distance_limit = float(
        max_route_distance if max_route_distance is not None else
        routing_graph.graph.get("max_distance", default_max_distance)
    )
    fleet_dual = float(fleet_dual)
    if not math.isfinite(capacity) or capacity < 0:
        raise ValueError("capacity must be finite and nonnegative")
    if math.isnan(distance_limit) or distance_limit < 0:
        raise ValueError("max_route_distance must be nonnegative")
    if not math.isfinite(fleet_dual):
        raise ValueError("fleet_dual must be finite")

    log(
        f"Starting ESPPRC pricing with {len(customers)} customers, "
        f"{len(depots)} depots, capacity={capacity:g}, "
        f"label_limit={max_labels:,}."
    )

    bits = {customer: 1 << i for i, customer in enumerate(customers)}
    demands, duals = {}, {}
    for customer in customers:
        demand = float(routing_graph.nodes[customer].get("demand", 0))
        if not math.isfinite(demand) or demand < 0:
            raise ValueError(f"invalid demand for customer {customer!r}")
        try:
            dual = float(dual_prices[customer])  # type: ignore[index]
        except (KeyError, IndexError, TypeError) as error:
            raise ValueError(f"missing dual for customer {customer!r}") from error
        if not math.isfinite(dual):
            raise ValueError(f"invalid dual for customer {customer!r}")
        demands[customer], duals[customer] = demand, dual

    edge_cache = {}

    def edge_cost(first, second):
        key = (first, second)
        if key in edge_cache:
            return edge_cache[key]
        data = routing_graph.get_edge_data(first, second)
        if data is None:
            edge_cache[key] = None
            return None
        if weight not in data:
            raise ValueError(f"edge {key!r} has no {weight!r} weight")
        cost = float(data[weight])
        if not math.isfinite(cost) or cost < 0:
            raise ValueError("travel weights must be finite and nonnegative")
        edge_cache[key] = cost
        return cost

    labels: list[_Label] = []
    buckets, queue = {}, []
    counter = itertools.count()
    dominated_count = 0
    next_progress_report = progress_interval
    terminals = {}

    def add_label(label):
        nonlocal dominated_count, next_progress_report
        key = (label.depot, label.node)
        bucket = buckets.setdefault(key, [])
        new_index = len(labels)
        if any(labels[i].active and _dominates(labels[i], label, i, new_index)
               for i in bucket):
            dominated_count += 1
            return None
        kept = []
        for i in bucket:
            old = labels[i]
            if not old.active:
                continue
            if _dominates(label, old, new_index, i):
                old.active = False
                dominated_count += 1
            else:
                kept.append(i)
        labels.append(label)
        kept.append(new_index)
        buckets[key] = kept
        heapq.heappush(queue, (
            label.reduced_cost, label.distance, label.load,
            next(counter), new_index,
        ))
        if verbose and len(labels) >= next_progress_report:
            log(
                f"Created {len(labels):,} labels; queue={len(queue):,}; "
                f"dominated/pruned={dominated_count:,}; "
                f"improving route sets={len(terminals):,}."
            )
            while next_progress_report <= len(labels):
                next_progress_report += progress_interval
        return new_index

    exhausted = True
    log("Seeding one initial label per depot...")
    for depot in depots:
        if len(labels) >= max_labels:
            exhausted = False
            break
        add_label(_Label(depot, depot, None, 0, 0, 0, -fleet_dual))

    # Visit orders serving the same customer set are one master column. Keep
    # the cheapest terminal path for each (depot, customer set).
    stop = False
    expanded_count = 0
    while queue and not stop:
        if (time_limit_seconds is not None and
                time.perf_counter() - started >= time_limit_seconds):
            exhausted = False
            break
        label_index = heapq.heappop(queue)[-1]
        label = labels[label_index]
        if not label.active:
            continue
        expanded_count += 1
        for customer in customers:
            bit = bits[customer]
            if label.mask & bit:
                continue
            load = label.load + demands[customer]
            if load > capacity + EPS:
                continue
            outward = edge_cost(label.node, customer)
            home = edge_cost(customer, label.depot)
            if outward is None or home is None:
                continue
            distance = label.distance + outward
            if distance + home > distance_limit + EPS:
                continue
            if len(labels) >= max_labels:
                exhausted, stop = False, True
                break
            child = _Label(
                label.depot, customer, label_index, label.mask | bit, load,
                distance, label.reduced_cost + outward - duals[customer],
            )
            child_index = add_label(child)
            if child_index is None:
                continue
            route_cost = distance + home
            route_rc = child.reduced_cost + home
            if route_rc < reduced_cost_threshold - EPS:
                key = (label.depot, child.mask)
                candidate = (route_rc, route_cost, child_index)
                previous = terminals.get(key)
                if previous is None or candidate[:2] < previous[:2]:
                    terminals[key] = candidate

    if not exhausted:
        reason = (
            "time limit"
            if (
                time_limit_seconds is not None
                and time.perf_counter() - started >= time_limit_seconds
            )
            else "label limit"
        )
        log(f"Search stopped at the {reason} before exhausting the label queue.")
    else:
        log("Label queue exhausted; pricing search is complete.")

    routes = []
    ranked = sorted(terminals.values(), key=lambda item: (item[0], item[1], item[2]))
    for reduced_cost, true_cost, terminal_index in ranked[:max_routes]:
        path, walk = [], terminal_index
        while walk is not None:
            current = labels[walk]
            if current.node != current.depot:
                path.append(current.node)
            walk = current.parent
        path.reverse()
        terminal = labels[terminal_index]
        routes.append(PricedRoute(
            (terminal.depot, *path, terminal.depot), tuple(path),
            terminal.depot, terminal.load, true_cost, reduced_cost,
        ))

    log(
        f"Pricing summary: expanded={expanded_count:,}, "
        f"created={len(labels):,}, dominated/pruned={dominated_count:,}, "
        f"negative route sets={len(ranked):,}, returned={len(routes):,}."
    )

    return PricingResult(
        routes, customers, depots, len(labels), dominated_count, exhausted,
        time.perf_counter() - started, len(ranked),
    )


class ESPPRCSolver:
    """Reusable object wrapper around :func:`price_routes`."""

    def __init__(self, routing_graph: nx.Graph):
        self.routing_graph = routing_graph

    def solve(self, dual_prices, **kwargs):
        return price_routes(self.routing_graph, dual_prices, **kwargs)
