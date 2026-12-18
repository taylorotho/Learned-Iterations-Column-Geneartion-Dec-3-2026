# Learned-policy vs. Hexaly CVRP comparison

This experiment generates 10 deterministic instances with the exact geographic
generator in `interactive_cg` (seeds 42–51), solves each with the frozen Monte
Carlo column-generation policy and Hexaly 15.0, validates both integer
solutions, and writes per-instance problem and route graphs. The default is
Policy 2.0 in `policy_2.csv`. It observes only the remaining-time bin and uses
the action with the highest Q-value recorded anywhere in that bin. This avoids
the stale Python class references in the older training pickle and does not
update learned values during evaluation.

Policy 1.0 remains available with:

```bash
python optimality_comparision/compare.py \
  --policy rl_montecarlo_for_cg/policy.csv
```

The comparison can also evaluate the greedy policy directly from a trusted
training checkpoint Q-table. Both recording formats are inferred from their
parent directories:

```bash
python optimality_comparision/compare.py \
  --policy rl_montecarlo_for_cg/rl_model/training.pkl \
  --label previous-pricing

python optimality_comparision/compare.py \
  --policy rl_montecarlo_for_cg_but_no_previous_pricing_state/rl_model/training_remaining_time.pkl \
  --label remaining-time-only
```

These commands write to `output_previous-pricing/` and
`output_remaining-time-only/`. Use `--rl-dir` when a checkpoint has been moved
outside its original RL directory. Python pickle files must only be loaded from
trusted sources.

The Hexaly model intentionally matches the learned restricted master rather
than Hexaly's canonical CVRP template:

- multi-depot routes, with each route free to select its home depot;
- customer coverage **at least once** (`cover`, matching Gurobi's `>= 1`);
- at most 35 nonempty routes;
- capacity 206 and maximum route distance 55;
- the same complete graph and TSPLIB/Hexaly `EUC_2D` rounded costs.

Because this is set covering, a customer may occur in more than one selected
route. The comparison records `*_duplicate_visits` for both solvers.

## Run

Install the requirements and configure both solver licenses. Hexaly accepts a
license through `HX_LICENSE_PATH`; Gurobi uses its normal license discovery.

```bash
python -m pip install -r optimality_comparision/requirements.txt
python optimality_comparision/compare.py
```

Hexaly receives 60 seconds per instance by default. Override that with
`--hexaly-time-limit`. To create only the 10 JSON instances and their problem
graphs (no solver licenses needed):

```bash
python optimality_comparision/compare.py --generate-only
```

Outputs are written under `optimality_comparision/output/`:

- `instances/*.json`: complete reproducible graph data;
- `problem_graphs/*.png`: one geographic problem graph per instance;
- `solutions/*.json`: both route sets and solver metadata;
- `solution_graphs/*.png`: side-by-side route comparisons;
- `comparison.csv`: objective, timing, route, duplicate-coverage, and status comparison.

The learned-policy objective is the optimum of its generated restricted master,
not a proof of global CVRP optimality. Hexaly's result is its incumbent at the
configured time limit; `hexaly_bound` and `hexaly_reported_gap` are retained
when the API supplies them.
