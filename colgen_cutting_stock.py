"""Route-based column-generation scaffold for the CVRP.

Adapted from Gurobi's cutting-stock column-generation notebook:
https://github.com/Gurobi/modeling-examples/tree/master/colgen_cutting_stock
"""

import gurobipy as gp
from gurobipy import GRB

from greedy_algorithim import build_greedy_solution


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
    """Placeholder for the deferred route-pricing problem."""

    def __init__(self):
        self.model = None

    def setup(self, *args, **kwargs):
        raise NotImplementedError(
            "The CVRP pricing subproblem will be implemented in a later step."
        )

    def update(self, *args, **kwargs):
        raise NotImplementedError(
            "The CVRP pricing subproblem will be implemented in a later step."
        )


class CVRP:
    def __init__(self, customers, demands, capacity, max_vehicles, travel_costs):
        """We will need to analyze these parameters. I don't believe most of these need to be stored for the optimiztaion.
        Namely, we could remove demands (our model doesn't include demands). What is the difference between 
        travel costs and route costs in the formulation? We should keep track of the variables / all the routes."""
        self.customers = customers
        self.demands = demands
        self.capacity = capacity
        self.max_vehicles = max_vehicles
        self.travel_costs = travel_costs
        self.route_incidence = None
        self.route_costs = None
        self.duals = {customer: 0 for customer in customers}
        self.routes = []
        self.solution = {}
        self.master = MasterProblem()
        self.subproblem = SubProblem()

    def _initialize_routes(self):
        # Consider a greedy packing approach and a google or tools approach.
        raise NotImplementedError(
            "Initial feasible CVRP routes have not been implemented."
        )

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
    # CVRP instance data will come from google or tools in a later step.
    # customers = ...
    # demands = ...
    # capacity = ...
    # max_vehicles = ...
    # travel_costs = ...
    # cvrp = CVRP(customers, demands, capacity, max_vehicles, travel_costs)
    # cvrp.solve()
    pass
