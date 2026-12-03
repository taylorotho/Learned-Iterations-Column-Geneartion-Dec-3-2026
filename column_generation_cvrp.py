"""Route-based column-generation scaffold for the CVRP.

Adapted from Gurobi's cutting-stock column-generation notebook:
https://github.com/Gurobi/modeling-examples/tree/master/colgen_cutting_stock
"""

import math

import gurobipy as gp
from gurobipy import GRB
from dynamic_programming import ESPPRCSolver, identify_nodes

from greedy_algorithim import build_greedy_solution

#This is the master problem. The route incidence and associated costs must be explitetly added. 
class MasterProblem:
    def __init__(self):
        self.model = gp.Model("master")
        self.vars = None
        self.coverage_constrs = None
        self.fleet_constr = None
        self.greedy_solution = None

    def setup(
        self,
        route_incidence,
        route_costs,
        customers,
        max_vehicles,
        route_paths=None,
    ):
        num_routes = len(route_incidence)
        self.greedy_solution = build_greedy_solution(
            route_incidence,
            route_costs,
            customers,
            max_vehicles,
            route_paths=route_paths,
        )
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
                == 1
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


#Subproblem refers to the pricing problem.
class SubProblem:
    """Dynamic-programming pricing problem for generating CVRP routes."""

    def __init__(self):
        self.solver = None
        self.dual_prices = {}
        self.fleet_dual = 0.0

    def setup(self, routing_graph):
        self.solver = ESPPRCSolver(routing_graph)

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

        # Work with a private copy because explicit overrides are also graph
        # metadata consumed by ESPPRCSolver.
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
        self.master = MasterProblem()
        self.subproblem = SubProblem()
        self.subproblem.setup(self.routing_graph)

    def _initialize_routes(self):
        # Consider a greedy packing approach and a google or tools approach.
        raise NotImplementedError(
            "Initial feasible CVRP routes have not been implemented."
        )

    #This is a very comprehensive function. It runs the whole iterative algorithim. 
    #It initializes routes, sets up the master an the subproblem
    def _generate_routes(self):
        """_generate_routes will call mulitple iterations of variable introductions. 
        This is the meat of the huerstic. This will need to get largely edited. To ai, do
        not edit this until we specifically focus here."""
        self._initialize_routes()
        self.master.setup(
            self.route_incidence,
            self.route_costs,
            self.customers,
            self.max_vehicles,
            route_paths=self.routes,
        )

        while True:
            self.master.model.optimize()
            self.duals = self.master.model.getAttr(
                "pi", self.master.coverage_constrs
            )

            # Call the route-pricing subproblem here after it is implemented.
            raise NotImplementedError(
                "The CVRP pricing subproblem will be implemented in a later step."
            )

    def solve(self):
        """Generate routes by LP column generation, then solve the restricted MIP."""
        self._generate_routes()

        # Solve the final restricted integer master after column generation.
        # This is a restricted-MIP heuristic, not branch-and-price.
        self.master.model.setAttr("vType", self.master.vars, GRB.BINARY)
        self.master.model.optimize()

        for route, var in self.master.vars.items():
            if var.x > 0.0:
                self.solution[route] = var.x


if __name__ == "__main__":
    # from routing_problem import build_routing_graph
    # cvrp = CVRP(build_routing_graph())
    # cvrp.solve()
    pass
