"""Route-based column-generation scaffold for the CVRP.

Adapted from Gurobi's cutting-stock column-generation notebook:
https://github.com/Gurobi/modeling-examples/tree/master/colgen_cutting_stock
"""

import math
import time
from collections import deque
from dataclasses import dataclass

import gurobipy as gp
import numpy as np
from gurobipy import GRB
from cpp_pricing import CppESPPRCSolver
from cg_controller import (
    CGDualVector,
    CGTerminationAction,
    CGIterationAction,
    CGIterationState,
    CGPricingSummary,
    FixedCGController,
    validated_action,
)
from dynamic_programming import identify_nodes

from greedy_algorithim import build_greedy_routes, validate_closed_routes


REDUCED_COST_TOLERANCE = 1e-6
PRICING_TIME_BUDGET_SECONDS = 60.0
REWARD_GRACE_PERIOD_SECONDS = 5.0 * 60.0
REWARD_PENALTY_INTERVAL_SECONDS = 15.0
REWARD_PENALTY_MULTIPLIER = 0.9


def calculate_terminal_reward(
    greedy_objective,
    integer_objective,
    elapsed_seconds,
):
    """Return percent improvement, penalized per full 15 seconds after 5 minutes."""
    greedy_objective = float(greedy_objective)
    integer_objective = float(integer_objective)
    elapsed_seconds = float(elapsed_seconds)
    if not all(math.isfinite(value) for value in (
        greedy_objective, integer_objective, elapsed_seconds
    )):
        raise ValueError("reward inputs must be finite")
    if greedy_objective < 0.0 or integer_objective < 0.0:
        raise ValueError("reward objectives must be nonnegative")
    if elapsed_seconds < 0.0:
        raise ValueError("reward elapsed time must be nonnegative")
    if greedy_objective == 0.0:
        if integer_objective != 0.0:
            raise ValueError("a zero greedy objective requires a zero final objective")
        percent_improvement = 0.0
    else:
        percent_improvement = (
            (greedy_objective - integer_objective) / greedy_objective * 100.0
        )
    penalty_intervals = max(0, math.floor(
        (elapsed_seconds - REWARD_GRACE_PERIOD_SECONDS)
        / REWARD_PENALTY_INTERVAL_SECONDS
    ))
    return percent_improvement * (
        REWARD_PENALTY_MULTIPLIER ** penalty_intervals
    )


def _select_spread_candidates(candidates, max_columns):
    """Select distinct candidates spread across their negative reduced costs.

    Candidate tuples contain ``(signature, priced_route, reduced_cost)``. The
    targets include the most-negative eligible reduced cost and zero. Targets
    are matched from left to right to the nearest candidate that has not
    already been selected.
    """
    selection_count = min(max_columns, len(candidates))
    if selection_count == 0:
        return []

    minimum_reduced_cost = min(candidate[2] for candidate in candidates)
    targets = np.linspace(minimum_reduced_cost, 0.0, selection_count)
    remaining = list(range(len(candidates)))
    selected = []

    for target in targets:
        selected_index = min(
            remaining,
            key=lambda index: (
                abs(candidates[index][2] - target),
                candidates[index][2],
                index,
            ),
        )
        selected.append(candidates[selected_index])
        remaining.remove(selected_index)

    return selected


class IncompletePricingError(RuntimeError):
    """Limited pricing stopped before it could certify convergence."""



@dataclass(frozen=True)
class CVRPSolution:
    """Validated result of the restricted integer master problem."""

    status: int
    status_name: str
    objective: float
    lp_bound: float
    selected_route_indices: tuple[int, ...]
    selected_routes: tuple[tuple, ...]
    route_values: tuple[tuple[int, float], ...]
    iteration_statistics: tuple[dict, ...]
    greedy_objective: float
    elapsed_seconds: float
    reward: float
    termination_state: str


def _status_name(status):
    """Return a readable name for a Gurobi status code."""
    names = {
        GRB.LOADED: "LOADED",
        GRB.OPTIMAL: "OPTIMAL",
        GRB.INFEASIBLE: "INFEASIBLE",
        GRB.INF_OR_UNBD: "INF_OR_UNBD",
        GRB.UNBOUNDED: "UNBOUNDED",
        GRB.CUTOFF: "CUTOFF",
        GRB.ITERATION_LIMIT: "ITERATION_LIMIT",
        GRB.NODE_LIMIT: "NODE_LIMIT",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.NUMERIC: "NUMERIC",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.INPROGRESS: "INPROGRESS",
        GRB.USER_OBJ_LIMIT: "USER_OBJ_LIMIT",
    }
    return names.get(status, f"UNKNOWN_STATUS_{status}")

#This is the master problem. The route incidence and associated costs must be explitetly added. 
class MasterProblem:
    def __init__(self):
        self.model = gp.Model("master")
        # One solver thread per process: parallel training runs one episode per
        # core, and pricing is time-budgeted, so Gurobi must not compete for CPUs.
        self.model.Params.Threads = 1
        self.vars = None
        self.coverage_constrs = None
        self.fleet_constr = None
        self.greedy_solution = None
        self._column_keys = set()

    def setup(
        self,
        route_incidence,
        route_costs,
        customers,
        max_vehicles,
        route_paths=None,
    ):
        num_routes = len(route_incidence)
        if len(route_costs) != num_routes:
            raise ValueError("route_incidence and route_costs must be index-aligned")
        if route_paths is not None:
            validate_closed_routes(route_paths, num_routes)
        for customer in customers:
            coverage = sum(row[customer] for row in route_incidence)
            if coverage < 1:
                raise ValueError(
                    f"initial routes must cover customer {customer!r} at least once"
                )
        if num_routes > max_vehicles:
            raise ValueError("initial route count exceeds max_vehicles")
        self.greedy_solution = tuple(range(num_routes))
        self._column_keys = {
            (
                tuple(route_incidence[route][customer] for customer in customers),
                float(route_costs[route]),
            )
            for route in range(num_routes)
        }
        route_objectives = {route: route_costs[route] for route in range(num_routes)}
        self.vars = self.model.addVars(
            num_routes,
            obj=route_objectives,
            name="Route",
        )
        self.coverage_constrs = self.model.addConstrs(
            (
                gp.quicksum(
                    route_incidence[route][customer] * self.vars[route]
                    for route in range(num_routes)
                )
                >= 1 
                for customer in customers
            ),
            name="Coverage",
        )
        self.fleet_constr = self.model.addConstr(
            self.vars.sum() <= max_vehicles,
            name="Fleet",
        )
        self.model.modelSense = GRB.MINIMIZE
        # Turning off output because of the iterative procedure.
        self.model.params.outputFlag = 0
        self.model.update()

        # Keep the feasible construction as a MIP start for the final binary
        # restricted master problem.
        selected_routes = set(self.greedy_solution)
        for route, var in self.vars.items():
            var.Start = 1.0 if route in selected_routes else 0.0

    #Update is where we add new variables
    def update(self, incidence, route_cost, index):
        coefficients = [incidence[customer] for customer in self.coverage_constrs]
        column_key = (tuple(coefficients), float(route_cost))
        if column_key in self._column_keys:
            raise ValueError("duplicate route column")
        constraints = list(self.coverage_constrs.values())
        coefficients.append(1)
        constraints.append(self.fleet_constr)
        new_col = gp.Column(coeffs=coefficients, constrs=constraints)
        self.vars[index] = self.model.addVar(
            obj=route_cost,
            column=new_col,
            name=f"Route[{index}]",
        )
        self.model.update()
        self._column_keys.add(column_key)


#Subproblem refers to the pricing problem.
class SubProblem:
    """Dynamic-programming pricing problem for generating CVRP routes."""

    def __init__(self):
        self.solver = None
        self.dual_prices = {}
        self.fleet_dual = 0.0

    def setup(self, routing_graph):
        self.solver = CppESPPRCSolver(routing_graph)

    def update(self, dual_prices, fleet_dual=0.0, **kwargs):
        if self.solver is None:
            raise RuntimeError("call SubProblem.setup() before update()")
        self.dual_prices = dict(dual_prices)
        self.fleet_dual = float(fleet_dual)
        return self.solver.solve(
            self.dual_prices,
            fleet_dual=self.fleet_dual,
            **kwargs,
        )


class CVRP:
    def __init__(
        self,
        routing_graph,
        *,
        capacity=None,
        max_vehicles=None,
        weight="weight",
        pricing_max_routes=500,
        pricing_max_labels=300_000,
        pricing_time_limit_seconds=None,
        max_column_generation_iterations=30,
        max_columns_per_iteration=500,
        controller=None,
        verbose=True,
    ):
        """Create a CVRP solver from the graph used by route pricing.

        The routing graph is the single source of truth for node roles,
        customer demands, and edge travel costs. ``capacity`` and
        ``max_vehicles`` may override the corresponding graph metadata for an
        experiment without modifying the caller's graph.

        Customer nodes require ``node_type='customer'`` and a nonnegative
        ``demand``. Depot nodes require ``node_type='depot'``. Every edge used
        for travel must have a finite, nonnegative ``weight`` attribute (or the
        attribute named by ``weight``).
        """
        if not isinstance(weight, str) or not weight:
            raise ValueError("weight must be a nonempty edge-attribute name")
        if pricing_max_routes < 1:
            raise ValueError("pricing_max_routes must be positive")
        if pricing_max_labels < 1:
            raise ValueError("pricing_max_labels must be positive")
        if max_column_generation_iterations < 1:
            raise ValueError("max_column_generation_iterations must be positive")
        default_action = CGIterationAction(
            pricing_max_labels=int(pricing_max_labels),
            max_columns_per_iteration=int(max_columns_per_iteration),
        )
        if max_columns_per_iteration < 1:
            raise ValueError("max_columns_per_iteration must be positive")
        if (
            pricing_time_limit_seconds is not None
            and pricing_time_limit_seconds < 0
        ):
            raise ValueError("pricing_time_limit_seconds must be nonnegative")


        # Work with a private copy because explicit overrides are also graph
        # metadata consumed by the C++ ESPPRC solver.
        self.routing_graph = routing_graph.copy()
        self.customers, self.depots = identify_nodes(self.routing_graph)

        if capacity is None:
            if "capacity" not in self.routing_graph.graph:
                raise ValueError(
                    "routing graph must define graph['capacity'] or capacity "
                    "must be supplied"
                )
            capacity = self.routing_graph.graph["capacity"]
        self.capacity = float(capacity)
        if not math.isfinite(self.capacity) or self.capacity <= 0:
            raise ValueError("capacity must be finite and positive")

        if max_vehicles is None:
            if "max_vehicles" not in self.routing_graph.graph:
                raise ValueError(
                    "routing graph must define graph['max_vehicles'] or "
                    "max_vehicles must be supplied"
                )
            max_vehicles = self.routing_graph.graph["max_vehicles"]
        if isinstance(max_vehicles, bool):
            raise ValueError("max_vehicles must be a positive integer")
        try:
            integer_max_vehicles = int(max_vehicles)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("max_vehicles must be a positive integer") from error
        if integer_max_vehicles <= 0 or integer_max_vehicles != max_vehicles:
            raise ValueError("max_vehicles must be a positive integer")
        self.max_vehicles = integer_max_vehicles

        self.demands = {}
        for customer in self.customers:
            if "demand" not in self.routing_graph.nodes[customer]:
                raise ValueError(f"customer {customer!r} has no demand")
            demand = float(self.routing_graph.nodes[customer]["demand"])
            if not math.isfinite(demand) or demand < 0:
                raise ValueError(f"customer {customer!r} has an invalid demand")
            if demand > self.capacity:
                raise ValueError(
                    f"customer {customer!r} demand {demand} exceeds vehicle "
                    f"capacity {self.capacity}"
                )
            self.demands[customer] = demand

        self.weight = weight
        # Pricing must return enough routes for the column selector to reach
        # its per-iteration limit whenever that many eligible negative routes
        # exist.
        self.pricing_max_routes = max(
            int(pricing_max_routes),
            int(max_columns_per_iteration),
        )
        self.pricing_max_labels = int(pricing_max_labels)
        self.pricing_time_limit_seconds = pricing_time_limit_seconds
        self.max_column_generation_iterations = int(
            max_column_generation_iterations
        )
        self.max_columns_per_iteration = int(max_columns_per_iteration)
        self.controller = (
            FixedCGController(default_action) if controller is None else controller
        )
        self.verbose = bool(verbose)
        self.travel_costs = {}
        for first, second, edge_data in self.routing_graph.edges(data=True):
            if weight not in edge_data:
                raise ValueError(
                    f"edge {(first, second)!r} has no {weight!r} travel cost"
                )
            travel_cost = float(edge_data[weight])
            if not math.isfinite(travel_cost) or travel_cost < 0:
                raise ValueError(
                    f"edge {(first, second)!r} has an invalid travel cost"
                )
            self.travel_costs[first, second] = travel_cost
            if not self.routing_graph.is_directed():
                self.travel_costs[second, first] = travel_cost

        self.routing_graph.graph["capacity"] = self.capacity
        self.routing_graph.graph["max_vehicles"] = self.max_vehicles
        self.route_incidence = None
        self.route_costs = None
        self.duals = {customer: 0.0 for customer in self.customers}
        self.routes = []
        self.solution = {}
        self.iteration_statistics = []
        self.dual_history = deque(maxlen=1)
        self.previous_master_objective = None
        self.previous_pricing = None
        self.last_controller_action = None
        self.termination_state = None
        self.cumulative_pricing_seconds = 0.0
        self.greedy_objective = None
        self.episode_elapsed_seconds = 0.0
        self.episode_reward = None
        self.episode_decisions = []
        self.last_result = None
        self._reset_episode_state()
        self._solve_started = False
        self.master = MasterProblem()
        self.subproblem = SubProblem()
        self.subproblem.setup(self.routing_graph)

    def _log(self, message):
        """Print a progress message immediately when verbose output is enabled."""
        if self.verbose:
            print(f"[CVRP] {message}", flush=True)

    def _initialize_routes(self):
        self._log("Building the initial feasible routes with the greedy heuristic...")
        initial = build_greedy_routes(
            self.routing_graph,
            capacity=self.capacity,
            max_vehicles=self.max_vehicles,
            weight=self.weight,
        )
        self.routes = initial.route_paths
        self.route_incidence = initial.route_incidence
        self.route_costs = initial.route_costs
        self._log(
            f"Initial solution contains {len(self.routes)} routes "
            f"covering {len(self.customers)} customers."
        )

    def _dual_vector(self, customer_duals, fleet_dual):
        """Return a hashable dual vector in the solver's customer order."""
        return CGDualVector(
            tuple(
                (customer, float(customer_duals[customer]))
                for customer in self.customers
            ),
            float(fleet_dual),
        )

    def _reset_episode_state(self):
        """Clear solver-owned state before a new column-generation episode."""
        self.dual_history.clear()
        self.previous_master_objective = None
        self.previous_pricing = None
        self.last_controller_action = None
        self.termination_state = None
        self.cumulative_pricing_seconds = 0.0
        self.greedy_objective = None
        self.episode_elapsed_seconds = 0.0
        self.episode_reward = None
        self.episode_decisions.clear()

    def _remaining_pricing_time(self):
        return max(
            0.0,
            PRICING_TIME_BUDGET_SECONDS - self.cumulative_pricing_seconds,
        )

    def _run_pricing(self, duals, **kwargs):
        """Run one ESPRC call within the remaining cumulative time budget."""
        remaining = self._remaining_pricing_time()
        if remaining <= 0.0:
            raise RuntimeError("ESPRC pricing budget is exhausted")
        configured_limit = kwargs.get("time_limit_seconds")
        kwargs["time_limit_seconds"] = (
            remaining
            if configured_limit is None
            else min(float(configured_limit), remaining)
        )
        pricing = self.subproblem.update(duals, **kwargs)
        elapsed_seconds = float(pricing.elapsed_seconds)
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0.0:
            raise RuntimeError("ESPRC returned an invalid elapsed time")
        self.cumulative_pricing_seconds += elapsed_seconds
        return pricing

    def _eligible_candidates(
        self,
        pricing,
        best_cost_by_incidence,
        true_duals,
        true_fleet_dual,
    ):
        """Filter priced routes using true restricted-master reduced costs."""
        candidates = {}
        for priced_route in pricing.routes:
            signature = frozenset(priced_route.customers)
            incumbent = candidates.get(signature)
            if signature and (
                incumbent is None
                or priced_route.true_cost < incumbent.true_cost - 1e-9
            ):
                candidates[signature] = priced_route

        eligible = []
        for signature, priced_route in candidates.items():
            previous_cost = best_cost_by_incidence.get(signature, math.inf)
            reduced_cost = (
                priced_route.true_cost
                - sum(true_duals[customer] for customer in signature)
                - true_fleet_dual
            )
            if (
                priced_route.true_cost < previous_cost - 1e-9
                and reduced_cost < -REDUCED_COST_TOLERANCE
            ):
                eligible.append((signature, priced_route, reduced_cost))
        return eligible

    # This method owns the complete iterative column-generation algorithm.
    def _generate_routes(self):
        """Generate route columns until true-dual pricing proves convergence."""
        self._initialize_routes()
        self.greedy_objective = float(sum(self.route_costs))
        self._log("Creating the restricted master problem...")
        self.master.setup(
            self.route_incidence,
            self.route_costs,
            self.customers,
            self.max_vehicles,
            route_paths=self.routes,
        )

        best_cost_by_incidence = {}
        for route, incidence in enumerate(self.route_incidence):
            signature = frozenset(
                customer for customer in self.customers if incidence[customer]
            )
            best_cost_by_incidence[signature] = min(
                self.route_costs[route],
                best_cost_by_incidence.get(signature, math.inf),
            )

        previous_duals = None
        for iteration in range(1, self.max_column_generation_iterations + 1):
            cumulative_at_iteration_start = self.cumulative_pricing_seconds
            self._log(
                f"Column-generation iteration {iteration}/"
                f"{self.max_column_generation_iterations}: solving the master LP..."
            )
            self.master.model.optimize()
            if self.master.model.Status != GRB.OPTIMAL:
                raise RuntimeError(
                    "restricted master LP did not solve to optimality; "
                    f"status is {_status_name(self.master.model.Status)}"
                )

            master_objective = float(self.master.model.ObjVal)
            self.duals = dict(
                self.master.model.getAttr("Pi", self.master.coverage_constrs)
            )
            dual_sign_changes = (
                0
                if previous_duals is None
                else sum(
                    previous_duals[customer] * dual < 0.0
                    for customer, dual in self.duals.items()
                )
            )
            previous_duals = self.duals.copy()
            fleet_dual = float(self.master.fleet_constr.Pi)
            current_vector = self._dual_vector(self.duals, fleet_dual)
            observation = CGIterationState(
                iteration=iteration,
                master_objective=master_objective,
                objective_improvement=(
                    None
                    if self.previous_master_objective is None
                    else self.previous_master_objective - master_objective
                ),
                column_count=len(self.routes),
                current_duals=current_vector,
                dual_history=tuple(self.dual_history),
                previous_pricing=self.previous_pricing,
                last_action=self.last_controller_action,
                cumulative_pricing_seconds=self.cumulative_pricing_seconds,
                remaining_pricing_seconds=self._remaining_pricing_time(),
            )
            action = validated_action(
                self.controller.select_parameters(observation)
            )
            self.episode_decisions.append((observation, action))
            self.last_controller_action = action
            if isinstance(action, CGTerminationAction):
                self.termination_state = "controller_terminated"
                self._log(
                    "The controller selected termination; proceeding to the "
                    "restricted integer master."
                )
                return
            pricing_max_routes = max(
                self.pricing_max_routes,
                action.max_columns_per_iteration,
            )
            label_limit_text = (
                "no limit"
                if action.pricing_max_labels is None
                else f"{action.pricing_max_labels}"
            )


            self._log(
                f"Master LP objective is {master_objective:.6f}. Running route "
                f"pricing with max_labels={label_limit_text} and "
                f"max_columns={action.max_columns_per_iteration}..."
            )
            pricing = self._run_pricing(
                self.duals,
                fleet_dual=fleet_dual,
                capacity=self.capacity,
                max_routes=pricing_max_routes,
                max_labels=action.pricing_max_labels,
                time_limit_seconds=self.pricing_time_limit_seconds,
                weight=self.weight,
                verbose=self.verbose,
            )
            self._log(
                f"Pricing finished in {pricing.elapsed_seconds:.2f}s after "
                f"creating {pricing.labels_created} labels; found "
                f"{pricing.negative_route_count} negative-cost routes."
            )
            if not pricing.exhausted:
                self._log(
                    "Pricing reached its time or label limit; adding the best "
                    "routes found so far and continuing without a convergence "
                    "certificate."
                )

            eligible_candidates = self._eligible_candidates(
                pricing,
                best_cost_by_incidence,
                self.duals,
                fleet_dual,
            )
            selected_candidates = _select_spread_candidates(
                eligible_candidates,
                action.max_columns_per_iteration,
            )

            columns_added = 0
            for signature, priced_route, _reduced_cost in selected_candidates:
                incidence = {
                    customer: int(customer in signature)
                    for customer in self.customers
                }
                index = len(self.routes)
                self.routes.append(priced_route.path)
                self.route_incidence.append(incidence)
                self.route_costs.append(priced_route.true_cost)
                self.master.update(incidence, priced_route.true_cost, index)
                best_cost_by_incidence[signature] = priced_route.true_cost
                columns_added += 1


            iteration_pricing_seconds = (
                self.cumulative_pricing_seconds - cumulative_at_iteration_start
            )
            self.iteration_statistics.append(
                {
                    "iteration": iteration,
                    "master_objective": master_objective,
                    "objective_improvement": observation.objective_improvement,
                    "dual_sign_changes": dual_sign_changes,
                    "columns_added": columns_added,
                    "negative_routes_found": pricing.negative_route_count,
                    "pricing_exhausted": pricing.exhausted,
                    "pricing_labels": pricing.labels_created,
                    "pricing_seconds": iteration_pricing_seconds,
                    "cumulative_pricing_seconds": self.cumulative_pricing_seconds,
                    "remaining_pricing_seconds": self._remaining_pricing_time(),
                    "pricing_max_labels": action.pricing_max_labels,
                    "max_columns_per_iteration": action.max_columns_per_iteration,
                    "current_duals": self.duals.copy(),
                    "current_fleet_dual": fleet_dual,
                }
            )

            self.previous_master_objective = master_objective
            self.previous_pricing = CGPricingSummary(
                exhausted=pricing.exhausted,
                labels_created=pricing.labels_created,
                negative_route_count=pricing.negative_route_count,
                elapsed_seconds=iteration_pricing_seconds,
                columns_added=columns_added,
            )
            self.dual_history.append(current_vector)

            self._log(
                f"Iteration {iteration} added {columns_added} columns; "
                f"the master now contains {len(self.routes)} routes; "
                f"{dual_sign_changes} dual variables changed sign."
            )
            if self._remaining_pricing_time() <= 0.0:
                self.termination_state = "pricing_time_limit"
                self._log(
                    "The cumulative 60-second ESPRC budget is exhausted; "
                    "stopping column generation."
                )
                self.master.model.optimize()
                return

            if pricing.exhausted and columns_added == 0:
                self.termination_state = "converged"
                self._log("No improving columns remain; column generation converged.")
                return

        self.termination_state = "iteration_limit"
        self._log(
            "Column generation reached its iteration limit with improving "
            "columns remaining; proceeding to the restricted integer master."
        )
        self.master.model.optimize()

    def _validate_selected_routes(self, selected_indices):
        """Raise if selected master columns do not form a feasible CVRP solution."""
        if len(selected_indices) > self.max_vehicles:
            raise RuntimeError(
                "solver returned more selected routes than the fleet limit"
            )

        customer_set = set(self.customers)
        depot_set = set(self.depots)
        coverage = {customer: 0 for customer in self.customers}

        for route_index in selected_indices:
            try:
                path = tuple(self.routes[route_index])
                incidence = self.route_incidence[route_index]
                recorded_cost = float(self.route_costs[route_index])
            except (IndexError, KeyError, TypeError) as error:
                raise RuntimeError(
                    f"selected route {route_index} has incomplete route data"
                ) from error

            if len(path) < 3 or path[0] != path[-1]:
                raise RuntimeError(
                    f"selected route {route_index} is not a closed route"
                )
            if path[0] not in depot_set:
                raise RuntimeError(
                    f"selected route {route_index} does not start at a depot"
                )

            path_customers = path[1:-1]
            if any(node not in customer_set for node in path_customers):
                raise RuntimeError(
                    f"selected route {route_index} contains a non-customer stop"
                )
            if len(path_customers) != len(set(path_customers)):
                raise RuntimeError(
                    f"selected route {route_index} visits a customer repeatedly"
                )

            incidence_customers = set()
            for customer in self.customers:
                value = incidence[customer]
                if value not in (0, 1, False, True):
                    raise RuntimeError(
                        f"route {route_index} has nonbinary incidence for "
                        f"customer {customer!r}"
                    )
                if value:
                    incidence_customers.add(customer)
                    coverage[customer] += 1
            if incidence_customers != set(path_customers):
                raise RuntimeError(
                    f"selected route {route_index} path and incidence disagree"
                )

            load = sum(self.demands[customer] for customer in path_customers)
            if load > self.capacity + 1e-6:
                raise RuntimeError(
                    f"selected route {route_index} exceeds vehicle capacity"
                )

            try:
                calculated_cost = sum(
                    self.travel_costs[first, second]
                    for first, second in zip(path, path[1:])
                )
            except KeyError as error:
                raise RuntimeError(
                    f"selected route {route_index} uses a missing travel edge"
                ) from error
            if not math.isclose(
                calculated_cost, recorded_cost, rel_tol=1e-9, abs_tol=1e-6
            ):
                raise RuntimeError(
                    f"selected route {route_index} has inconsistent route cost"
                )

        invalid_coverage = {
            customer: count
            for customer, count in coverage.items()
            if count < 1
        }
        if invalid_coverage:
            raise RuntimeError(
                "selected routes do not cover every customer at least once: "
                f"{invalid_coverage}"
            )

    def solve(self):
        """Solve and return a validated restricted-master CVRP solution."""
        self._log(
            f"Starting solve with {len(self.customers)} customers, "
            f"{len(self.depots)} depots, and at most {self.max_vehicles} vehicles."
        )
        # A previous attempt may have converted the master variables to binary
        # or left a partially built model. Rebuild that model on every retry.
        if self._solve_started:
            self.master.model.dispose()
            self.master = MasterProblem()
        self._solve_started = True
        self.solution.clear()
        self.iteration_statistics.clear()
        self.last_result = None
        self._reset_episode_state()
        solve_started_at = time.perf_counter()

        self._generate_routes()

        lp_status = self.master.model.Status
        if lp_status != GRB.OPTIMAL:
            raise RuntimeError(
                "LP column generation did not finish optimally; status is "
                f"{_status_name(lp_status)}"
            )
        lp_bound = float(self.master.model.ObjVal)
        self._log(
            f"LP column generation complete with bound {lp_bound:.6f}. "
            "Solving the final restricted integer master..."
        )

        # Solve the final restricted integer master after column generation.
        # This is a restricted-MIP heuristic, not branch-and-price.
        self.master.model.setAttr("vType", self.master.vars, GRB.BINARY)
        # Gurobi's default IntFeasTol (1e-5) lets "binary" values like 0.99999
        # through, which makes ObjVal differ slightly from the exact sum of the
        # selected route costs. Tighten it so the two agree.
        self.master.model.Params.IntFeasTol = 1e-9
        self.master.model.optimize()

        status = self.master.model.Status
        if status != GRB.OPTIMAL:
            raise RuntimeError(
                "restricted integer master did not finish optimally; status is "
                f"{_status_name(status)}"
            )

        selected_indices = []
        route_values = []
        for route, var in self.master.vars.items():
            value = float(var.X)
            if not math.isclose(value, round(value), abs_tol=1e-6):
                raise RuntimeError(
                    f"binary route variable {route} has fractional value {value}"
                )
            if value > 0.5:
                selected_indices.append(route)
                route_values.append((route, value))
                self.solution[route] = value

        selected_indices.sort()
        route_values.sort()
        self._validate_selected_routes(selected_indices)

        expected_objective = sum(
            self.route_costs[route] for route in selected_indices
        )
        objective = float(self.master.model.ObjVal)
        if not math.isclose(
            objective, expected_objective, rel_tol=1e-9, abs_tol=1e-4
        ):
            raise RuntimeError(
                "restricted-master objective disagrees with selected route "
                f"costs: model={objective!r}, routes={expected_objective!r}"
            )

        self.episode_elapsed_seconds = time.perf_counter() - solve_started_at
        self.episode_reward = calculate_terminal_reward(
            self.greedy_objective,
            objective,
            self.episode_elapsed_seconds,
        )
        result = CVRPSolution(
            status=status,
            status_name=_status_name(status),
            objective=objective,
            lp_bound=lp_bound,
            selected_route_indices=tuple(selected_indices),
            selected_routes=tuple(
                tuple(self.routes[route]) for route in selected_indices
            ),
            route_values=tuple(route_values),
            iteration_statistics=tuple(
                dict(statistics) for statistics in self.iteration_statistics
            ),
            greedy_objective=self.greedy_objective,
            elapsed_seconds=self.episode_elapsed_seconds,
            reward=self.episode_reward,
            termination_state=self.termination_state,
        )
        self.last_result = result
        complete_episode = getattr(self.controller, "complete_episode", None)
        if complete_episode is not None:
            complete_episode(tuple(self.episode_decisions), self.episode_reward)
        self._log(
            f"Solve complete: status={result.status_name}, "
            f"objective={result.objective:.6f}, "
            f"reward={result.reward:.6f}, "
            f"selected_routes={len(result.selected_routes)}."
        )
        return result


if __name__ == "__main__":
    from routing_problem import build_routing_graph

    print("[CVRP] Building the routing graph...", flush=True)
    cvrp = CVRP(build_routing_graph())
    result = cvrp.solve()

    print("Status:", result.status_name)
    print("Objective:", result.objective)
    print("LP bound:", result.lp_bound)
    print("Selected routes:")
    for route in result.selected_routes:
        print(route)

    print("Iteration statistics:")
    for statistics in result.iteration_statistics:
        print(statistics)
