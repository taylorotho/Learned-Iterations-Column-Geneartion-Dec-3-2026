"""Python export of Gurobi's cutting-stock column-generation notebook.

Source:
https://github.com/Gurobi/modeling-examples/tree/master/colgen-cutting_stock
"""

import numpy as np
import gurobipy as gp
from gurobipy import GRB


class MasterProblem:
    def __init__(self):
        self.model = gp.Model("master")
        self.vars = None
        self.constrs = None

    def setup(self, patterns, demand):
        num_patterns = len(patterns)
        self.vars = self.model.addVars(num_patterns, obj=1, name="Pattern")
        self.constrs = self.model.addConstrs(
            (
                gp.quicksum(
                    patterns[pattern][piece] * self.vars[pattern]
                    for pattern in range(num_patterns)
                )
                >= demand[piece]
                for piece in demand.keys()
            ),
            name="Demand",
        )
        self.model.modelSense = GRB.MINIMIZE
        # Turning off output because of the iterative procedure.
        self.model.params.outputFlag = 0
        self.model.update()

    def update(self, pattern, index):
        new_col = gp.Column(coeffs=pattern, constrs=self.constrs.values())
        self.vars[index] = self.model.addVar(
            obj=1, column=new_col, name=f"Pattern[{index}]"
        )
        self.model.update()


#Subproblem refers to the pricing problem. 
class SubProblem:
    def __init__(self):
        self.model = gp.Model("subproblem")
        self.vars = {}
        self.constr = None

    def setup(self, stock_length, lengths, duals):
        self.vars = self.model.addVars(
            len(lengths), obj=duals, vtype=GRB.INTEGER, name="Frequency"
        )
        self.constr = self.model.addConstr(
            self.vars.prod(lengths) <= stock_length, name="Knapsack"
        )
        self.model.modelSense = GRB.MAXIMIZE
        # Turning off output because of the iterative procedure.
        self.model.params.outputFlag = 0
        # Stop pricing once the objective bound is <= 1, which implies a
        # nonnegative reduced cost for the entering column.
        self.model.params.bestBdStop = 1
        self.model.update()

    def update(self, duals):
        self.model.setAttr("obj", self.vars, duals)
        self.model.update()


class CuttingStock:
    def __init__(self, stock_length, pieces):
        self.stock_length = stock_length
        self.pieces, self.lengths, self.demand = gp.multidict(pieces)
        self.patterns = None
        self.duals = [0] * len(self.pieces)
        piece_reqs = [length * req for length, req in pieces.values()]
        self.min_rolls = np.ceil(np.sum(piece_reqs) / stock_length)
        self.solution = {}
        self.master = MasterProblem()
        self.subproblem = SubProblem()

    def _initialize_patterns(self):
        # Start with one homogeneous pattern for each piece type.
        patterns = []
        for idx, length in self.lengths.items():
            pattern = [0] * len(self.pieces)
            pattern[idx] = self.stock_length // length
            patterns.append(pattern)
        self.patterns = patterns

    def _generate_patterns(self):
        self._initialize_patterns()
        self.master.setup(self.patterns, self.demand)
        self.subproblem.setup(self.stock_length, self.lengths, self.duals)

        while True:
            self.master.model.optimize()
            self.duals = self.master.model.getAttr("pi", self.master.constrs)
            self.subproblem.update(self.duals)
            self.subproblem.model.optimize()
            reduced_cost = 1 - self.subproblem.model.objVal
            if reduced_cost >= 0:
                break

            pattern = [0] * len(self.pieces)
            for piece, var in self.subproblem.vars.items():
                if var.x > 0.5:
                    pattern[piece] = round(var.x)
            self.master.update(pattern, len(self.patterns))
            self.patterns.append(pattern)

    def solve(self):
        """Solve the LP relaxation using pure column generation."""
        self._generate_patterns()

        # The original restricted-MIP heuristic is disabled. It is not
        # branch-and-price, but it is outside pure column generation.
        self.master.model.setAttr("vType", self.master.vars, GRB.INTEGER)
        self.master.model.optimize()

        # Retain the fractional solution of the converged master LP.
        for pattern, var in self.master.vars.items():
            if var.x > 1e-6:
                self.solution[pattern] = var.x


if __name__ == "__main__":
    # Map each piece ID to [length, demand].
    orders = {
        0: [1380, 22],
        1: [1520, 25],
        2: [1560, 12],
        3: [1710, 14],
        4: [1820, 18],
        5: [1880, 18],
        6: [1930, 20],
        7: [2000, 10],
        8: [2050, 12],
        9: [2100, 14],
        10: [2140, 16],
        11: [2150, 18],
        12: [2200, 20],
    }

    cutting_stock = CuttingStock(5600, orders)
    cutting_stock.solve()
    print(cutting_stock.patterns)
    print(cutting_stock.solution)
    print(cutting_stock.min_rolls)
    print(sum(cutting_stock.solution.values()))



