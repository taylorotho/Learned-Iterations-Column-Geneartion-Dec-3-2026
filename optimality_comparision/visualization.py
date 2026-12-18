"""Geographic problem and solution plots modeled on ``interactive_cg``."""

from __future__ import annotations

import math
from pathlib import Path

from cvrp_instance import customers, depots


USA_OUTLINE = (
    (-124.8, 48.8), (-124.2, 42.0), (-117.1, 32.5), (-111.0, 31.3),
    (-106.5, 31.8), (-103.0, 29.8), (-97.0, 25.8), (-82.0, 24.5),
    (-80.0, 26.5), (-80.0, 32.0), (-75.0, 35.0), (-74.0, 40.5),
    (-67.0, 44.8), (-69.0, 47.5), (-82.0, 45.0), (-89.0, 47.0),
    (-95.0, 49.0),
)


def _setup_axis(axis, graph, title):
    from matplotlib.patches import Polygon

    positions = {node: graph.nodes[node]["pos"] for node in graph.nodes}
    axis.add_patch(Polygon(USA_OUTLINE, closed=True, facecolor="#f3f4f6",
                           edgecolor="#9ca3af", linewidth=1.0, zorder=0))
    axis.set_title(title, fontweight="semibold")
    axis.set_xlabel("Longitude")
    axis.set_ylabel("Latitude")
    axis.grid(color="#d1d5db", linewidth=0.45, alpha=0.6)
    xs = [position[0] for position in positions.values()]
    ys = [position[1] for position in positions.values()]
    axis.set_xlim(min(xs) - 2.0, max(xs) + 2.0)
    axis.set_ylim(min(ys) - 1.5, max(ys) + 1.5)
    axis.set_aspect(1.0 / math.cos(math.radians(sum(ys) / len(ys))))
    return positions


def save_problem_graph(graph, path: Path, *, seed: int) -> Path:
    """Render customers, demands, depots, and nearest-depot guide edges."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as effects

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(12, 7.5), constrained_layout=True)
    positions = _setup_axis(axis, graph, f"CVRP set-cover instance · seed={seed}")
    customer_ids = customers(graph)
    depot_ids = depots(graph)
    palette = plt.get_cmap("tab10")
    depot_colors = {depot: palette(index % palette.N) for index, depot in enumerate(depot_ids)}

    for customer in customer_ids:
        nearest = min(depot_ids, key=lambda depot: graph[customer][depot]["weight"])
        axis.plot(
            [positions[customer][0], positions[nearest][0]],
            [positions[customer][1], positions[nearest][1]],
            color=depot_colors[nearest], linewidth=0.35, alpha=0.18, zorder=1,
        )
    axis.scatter(
        [positions[node][0] for node in customer_ids],
        [positions[node][1] for node in customer_ids],
        s=16, color="#374151", edgecolors="white", linewidths=0.3, zorder=3,
    )
    for customer in customer_ids:
        axis.annotate(
            str(graph.nodes[customer]["demand"]), positions[customer], xytext=(2, 2),
            textcoords="offset points", fontsize=6, color="#111827",
            path_effects=[effects.withStroke(linewidth=1.25, foreground="white")], zorder=4,
        )
    for depot in depot_ids:
        axis.scatter(*zip(positions[depot]), s=150, marker="*", color=depot_colors[depot],
                     edgecolors="#111827", linewidths=0.7, zorder=5)
        axis.annotate(graph.nodes[depot].get("name", str(depot)), positions[depot],
                      xytext=(5, 5), textcoords="offset points", fontsize=8, fontweight="bold")
    axis.text(
        0.01, 0.01,
        f"customers={len(customer_ids)} · depots={len(depot_ids)} · "
        f"vehicles≤{graph.graph['max_vehicles']} · capacity={graph.graph['capacity']} · "
        f"route distance≤{graph.graph.get('max_distance', 'unbounded')}",
        transform=axis.transAxes, fontsize=9,
    )
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return path


def save_solution_comparison(graph, policy_result, hexaly_result, path: Path, *, seed: int) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, 2, figsize=(20, 7.5), sharex=True, sharey=True,
                                constrained_layout=True)
    panels = (
        (axes[0], policy_result.routes,
         f"Learned policy restricted integer\nobjective={policy_result.objective:,.1f} · "
         f"routes={len(policy_result.routes)} · duplicates={policy_result.duplicate_visits}"),
        (axes[1], hexaly_result.routes,
         f"Hexaly integer solution\nobjective={hexaly_result.objective:,.1f} · "
         f"routes={len(hexaly_result.routes)}"),
    )
    customer_ids = customers(graph)
    depot_ids = depots(graph)
    palette = plt.get_cmap("turbo")
    for axis, routes, title in panels:
        positions = _setup_axis(axis, graph, title)
        for route_index, route in enumerate(routes):
            points = [positions[node] for node in route]
            axis.plot([p[0] for p in points], [p[1] for p in points],
                      color=palette(route_index / max(len(routes) - 1, 1)),
                      linewidth=1.1, alpha=0.72, zorder=2)
        axis.scatter([positions[n][0] for n in customer_ids],
                     [positions[n][1] for n in customer_ids], s=12,
                     color="#374151", edgecolors="white", linewidths=0.25, zorder=3)
        axis.scatter([positions[n][0] for n in depot_ids],
                     [positions[n][1] for n in depot_ids], s=135, marker="*",
                     color="#fbbf24", edgecolors="#111827", linewidths=0.7, zorder=4)
    figure.suptitle(f"Matched multi-depot set-covering CVRP · seed={seed}",
                    fontsize=15, fontweight="semibold")
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return path
