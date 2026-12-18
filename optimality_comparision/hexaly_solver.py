"""Hexaly model matching the learned policy's multi-depot set-covering CVRP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import sys
import time

from cvrp_instance import customers, depots, validate_set_cover_solution


class HexalyUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class HexalyResult:
    status: str
    objective: float
    routes: tuple[tuple[int, ...], ...]
    elapsed_seconds: float
    objective_bound: float | None
    objective_gap: float | None


def solve_with_hexaly(
    graph, *, time_limit: int = 60, seed: int = 0, stall_seconds: float = 20.0
) -> HexalyResult:
    """Solve the graph with the same set-covering semantics as the policy RMP.

    Each list is one route, ``cover`` enforces coverage >= 1 across route lists,
    and a route-local depot decision reproduces the learned solver's ability to
    start a route at any configured depot.
    """
    try:
        import hexaly.optimizer as hx
    except ImportError as error:
        candidates = (
            Path.home() / ".local" / "hexaly_15_0" / "bin" / "python",
            Path("/opt/hexaly_15_0/bin/python"),
        )
        for candidate in candidates:
            if candidate.is_dir():
                sys.path.insert(0, str(candidate))
                try:
                    import hexaly.optimizer as hx
                    break
                except ImportError:
                    sys.path.remove(str(candidate))
        else:
            raise HexalyUnavailableError(
                "Hexaly is not installed. Install the supplied distribution or "
                "run `python -m pip install hexaly`, then configure HX_LICENSE_PATH."
            ) from error

    if not os.environ.get("HX_LICENSE_PATH") and not os.environ.get("HX_LICENSE_CONTENT"):
        user_license = Path.home() / ".local" / "hexaly_15_0" / "license.dat"
        if user_license.is_file():
            hx.HxVersion.set_license_path(str(user_license))

    customer_ids = customers(graph)
    depot_ids = depots(graph)
    customer_index = {node: index for index, node in enumerate(customer_ids)}
    demands = [int(graph.nodes[node]["demand"]) for node in customer_ids]
    customer_distances = [
        [0 if first == second else int(graph[first][second]["weight"]) for second in customer_ids]
        for first in customer_ids
    ]
    depot_distances = [
        [int(graph[depot][customer]["weight"]) for customer in customer_ids]
        for depot in depot_ids
    ]
    capacity = int(graph.graph["capacity"])
    max_vehicles = int(graph.graph["max_vehicles"])
    max_distance = graph.graph.get("max_distance")

    started = time.perf_counter()
    try:
        with hx.HexalyOptimizer() as optimizer:
            model = optimizer.model
            sequences = [model.list(len(customer_ids)) for _ in range(max_vehicles)]
            route_depots = [model.int(0, len(depot_ids) - 1) for _ in range(max_vehicles)]
            demand_array = model.array(demands)
            customer_distance_array = model.array(customer_distances)
            depot_distance_array = model.array(depot_distances)

            # This deliberately matches the learned restricted master (>= 1),
            # not the exact-partition constraint in Hexaly's canonical CVRP.
            model.constraint(model.cover(sequences))
            route_distances = []
            for sequence, route_depot in zip(sequences, route_depots):
                count = model.count(sequence)
                load = model.sum(
                    sequence,
                    model.lambda_function(lambda customer: demand_array[customer]),
                )
                model.constraint(load <= capacity)
                between_customers = model.sum(
                    model.range(1, count),
                    model.lambda_function(
                        lambda index: customer_distance_array[
                            sequence[index - 1]
                        ][sequence[index]]
                    ),
                )
                depot_legs = model.iif(
                    count > 0,
                    depot_distance_array[route_depot][sequence[0]]
                    + depot_distance_array[route_depot][sequence[count - 1]],
                    0,
                )
                distance = between_customers + depot_legs
                if max_distance is not None:
                    model.constraint(distance <= int(max_distance))
                route_distances.append(distance)

            objective = model.sum(route_distances)
            model.minimize(objective)
            model.close()
            optimizer.param.time_limit = int(time_limit)
            optimizer.param.seed = int(seed)
            optimizer.param.verbosity = 0

            last_progress_second = [-5]
            best_incumbent = [None]
            last_improvement = [started]

            def report_progress(active_optimizer, _callback_type):
                now = time.perf_counter()
                # Stop once the incumbent has not improved for stall_seconds.
                try:
                    if active_optimizer.solution.status in (
                        hx.HxSolutionStatus.FEASIBLE,
                        hx.HxSolutionStatus.OPTIMAL,
                    ):
                        incumbent = float(objective.value)
                        if best_incumbent[0] is None or incumbent < best_incumbent[0] - 1e-9:
                            best_incumbent[0] = incumbent
                            last_improvement[0] = now
                        elif now - last_improvement[0] >= stall_seconds:
                            print(
                                f"    stopping Hexaly: no improvement for {stall_seconds:g}s",
                                flush=True,
                            )
                            active_optimizer.stop()
                            return
                except Exception:
                    pass
                elapsed = int(now - started)
                if elapsed - last_progress_second[0] < 5:
                    return
                last_progress_second[0] = elapsed
                details = [f"elapsed={elapsed}s", f"limit={time_limit}s"]
                try:
                    status_value = active_optimizer.solution.status
                    bound_value = float(
                        active_optimizer.solution.get_objective_bound(0)
                    )
                    details.append(f"status={status_value}")
                    details.append(f"incumbent={float(objective.value):.0f}")
                    details.append(f"bound={bound_value:.0f}")
                except Exception:
                    # Preprocessing may tick before a feasible solution exists.
                    details.append("incumbent=pending")
                print("    Hexaly progress: " + ", ".join(details), flush=True)

            optimizer.param.time_between_ticks = 1
            optimizer.add_callback(hx.HxCallbackType.TIME_TICKED, report_progress)
            optimizer.solve()

            status = str(optimizer.solution.status)
            routes = []
            for sequence, route_depot in zip(sequences, route_depots):
                visited_indices = list(sequence.value)
                if not visited_indices:
                    continue
                depot = depot_ids[int(route_depot.value)]
                routes.append(
                    (depot, *(customer_ids[int(index)] for index in visited_indices), depot)
                )
            route_tuple = tuple(routes)
            metrics = validate_set_cover_solution(
                graph, route_tuple, expected_objective=float(objective.value)
            )
            try:
                bound = float(optimizer.solution.get_objective_bound(0))
                gap = float(optimizer.solution.get_objective_gap(0))
            except Exception:
                bound = None
                gap = None
    except HexalyUnavailableError:
        raise
    except Exception as error:
        message = str(error)
        if "license" in message.lower():
            raise HexalyUnavailableError(
                "Hexaly is installed but no usable license was found. Set "
                "HX_LICENSE_PATH to a Hexaly 15.0 license file."
            ) from error
        raise

    return HexalyResult(
        status=status,
        objective=metrics.objective,
        routes=route_tuple,
        elapsed_seconds=time.perf_counter() - started,
        objective_bound=bound,
        objective_gap=gap,
    )
