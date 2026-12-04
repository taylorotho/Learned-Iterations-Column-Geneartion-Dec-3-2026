"""Side-by-side geographic comparison of CVRP route solutions."""

from __future__ import annotations

import math
from pathlib import Path


def _route_cost(routing_graph, routes, weight):
    return sum(
        float(routing_graph[first][second][weight])
        for route in routes
        for first, second in zip(route, route[1:])
    )


def save_cvrp_solution_comparison(
    cvrp,
    result,
    save_path="cvrp_solution_comparison.png",
):
    """Save the initial greedy and final restricted-MIP solutions side by side."""
    greedy_indices = cvrp.master.greedy_solution
    if greedy_indices is None:
        raise ValueError("the CVRP model has no stored greedy solution")

    greedy_routes = tuple(tuple(cvrp.routes[index]) for index in greedy_indices)
    greedy_objective = sum(cvrp.route_costs[index] for index in greedy_indices)
    plot_solution_comparison(
        cvrp.routing_graph,
        greedy_routes,
        result.selected_routes,
        greedy_objective=greedy_objective,
        selected_objective=result.objective,
        weight=cvrp.weight,
        save_path=save_path,
    )
    return Path(save_path)

def plot_solution_comparison(
    routing_graph,
    greedy_routes,
    selected_routes,
    *,
    greedy_objective=None,
    selected_objective=None,
    weight="weight",
    save_path="cvrp_solution_comparison.png",
    show=False,
):
    """Plot greedy and restricted-MIP routes on synchronized USA maps."""
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Polygon

    from routing_problem import CONTIGUOUS_US_OUTLINE

    greedy_routes = tuple(tuple(route) for route in greedy_routes)
    selected_routes = tuple(tuple(route) for route in selected_routes)
    positions = {
        node: data.get("pos") for node, data in routing_graph.nodes(data=True)
    }
    missing_positions = [node for node, pos in positions.items() if pos is None]
    if missing_positions:
        raise ValueError(f"routing nodes have no position: {missing_positions[:5]}")

    customers = [
        node
        for node, data in routing_graph.nodes(data=True)
        if data.get("node_type") == "customer"
    ]
    depots = [
        node
        for node, data in routing_graph.nodes(data=True)
        if data.get("node_type") == "depot"
    ]
    if not customers or not depots:
        raise ValueError("routing graph must contain customers and depots")

    for route_group in (greedy_routes, selected_routes):
        for route in route_group:
            if len(route) < 3 or route[0] != route[-1]:
                raise ValueError(f"route is not closed: {route!r}")
            if any(node not in positions for node in route):
                raise ValueError(f"route contains a node outside the graph: {route!r}")

    if greedy_objective is None:
        greedy_objective = _route_cost(routing_graph, greedy_routes, weight)
    if selected_objective is None:
        selected_objective = _route_cost(routing_graph, selected_routes, weight)

    palette = plt.get_cmap("tab10")
    depot_colors = {depot: palette(index) for index, depot in enumerate(depots)}
    all_longitudes = [pos[0] for pos in positions.values()]
    all_latitudes = [pos[1] for pos in positions.values()]

    figure, axes = plt.subplots(
        1, 2, figsize=(18, 7.5), sharex=True, sharey=True, constrained_layout=True
    )
    panels = (
        (axes[0], greedy_routes, "Greedy solution", float(greedy_objective)),
        (axes[1], selected_routes, "Restricted integer solution", float(selected_objective)),
    )

    for axis, routes, title, objective in panels:
        axis.add_patch(
            Polygon(
                CONTIGUOUS_US_OUTLINE,
                closed=True,
                facecolor="#f3f4f6",
                edgecolor="#9ca3af",
                linewidth=1.0,
                zorder=0,
            )
        )
        for route in routes:
            route_positions = [positions[node] for node in route]
            axis.plot(
                [pos[0] for pos in route_positions],
                [pos[1] for pos in route_positions],
                color=depot_colors[route[0]],
                linewidth=1.25,
                alpha=0.78,
                zorder=2,
            )

        axis.scatter(
            [positions[node][0] for node in customers],
            [positions[node][1] for node in customers],
            s=13,
            color="#374151",
            edgecolors="white",
            linewidths=0.3,
            zorder=3,
        )
        for depot in depots:
            longitude, latitude = positions[depot]
            axis.scatter(
                [longitude],
                [latitude],
                s=125,
                marker="*",
                color=depot_colors[depot],
                edgecolors="#111827",
                linewidths=0.7,
                zorder=4,
            )

        axis.set_title(
            f"{title}\nobjective={objective:,.2f} · routes={len(routes)}",
            fontweight="semibold",
        )
        axis.set_xlabel("Longitude")
        axis.grid(color="#d1d5db", linewidth=0.45, alpha=0.6)
        axis.set_xlim(min(all_longitudes) - 2.0, max(all_longitudes) + 2.0)
        axis.set_ylim(min(all_latitudes) - 1.5, max(all_latitudes) + 1.5)
        mean_latitude = sum(all_latitudes) / len(all_latitudes)
        axis.set_aspect(1.0 / math.cos(math.radians(mean_latitude)))

    axes[0].set_ylabel("Latitude")
    figure.suptitle("CVRP route comparison", fontsize=16, fontweight="semibold")
    legend_handles = [
        Line2D(
            [0], [0], color=depot_colors[depot], marker="*", markersize=10,
            linewidth=2, label=str(routing_graph.nodes[depot].get("name", depot)),
        )
        for depot in depots
    ]
    figure.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=len(depots),
        frameon=False,
        title="Home depot / route color",
    )

    destination = Path(save_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(figure)
    return figure
