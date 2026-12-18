# Headless CVRP Column Generation

This directory contains the column-generation model migrated from
`interactive_cg`. It solves a capacitated vehicle-routing problem with a
Gurobi restricted master problem, a greedy initial solution, and a C++17
ESPPRC pricing solver. It has no graph plotting or image-generation behavior.

## Setup

Python 3.12, a C++17 compiler, and a working Gurobi installation and license
are required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

See `GUROBI_SETUP.md` for license details.

## Run the example

`routing_graphs.py` contains the example size and resource configuration.
`routing_problem.py` builds the reproducible NetworkX graph.

```bash
python column_generation_cvrp.py
```

The command prints solution and iteration data to the terminal. It does not
display or save a visualization.

## Train the Monte Carlo controller

Run repeated training episodes with one shared agent and a fresh CVRP solver
per episode:

```bash
python train_monte_carlo.py --episodes 500
```

The driver fixes `gamma=1` and linearly decays epsilon from `1.0` to `0.05`
over the first 80% of the requested episodes before holding it at `0.05`.
Change the fraction with `--epsilon-decay-fraction`. Consecutive graph seeds
start at 42 and solver output is quiet by default; `--help` lists all
exploration, seed, update, and iteration-limit options.

## Checkpoint and resume

Save the complete agent and training state after every episode by default:

```bash
python train_monte_carlo.py --episodes 500 --checkpoint rl_model/training.pkl
```

Resume with the same episode target, seeds, epsilon settings, update settings,
and solver options:

```bash
python train_monte_carlo.py --episodes 500 --resume-from rl_model/training.pkl
```

Use `--checkpoint-every N` to write less frequently. If `--checkpoint` is
omitted during resume, the source checkpoint is updated. Checkpoints use Python
pickle so arbitrary tabular states and actions can be restored; load only files
from trusted sources.
Checkpoints and exported policies created before the remaining-time-only state
change are incompatible; start a fresh training run instead of resuming them.


## Tests

```bash
pytest -q
```

Tests that use the restricted master require a usable Gurobi license. The C++
pricing test compiles `esprc.cpp` on first use and caches the executable in the
system temporary directory.

## Modules

- `cg_controller.py`: validated actions, immutable CG observations, and fixed-controller interface.
- `column_generation_cvrp.py`: restricted master, pricing loop, validation,
  and final restricted integer solve.
- `greedy_algorithim.py`: construction of the initial feasible route set.
- `train_monte_carlo.py`: repeated-solve Monte Carlo training driver.
- `training_checkpoint.py`: atomic save/load for resumable training state.
- `cpp_pricing.py` and `esprc.cpp`: production ESPPRC pricing implementation.
- `dynamic_programming.py`: Python pricing implementation and shared result
  types.
- `routing_problem.py` and `routing_graphs.py`: reproducible example instance.

## Graph interface

Pass `CVRP` a NetworkX graph with graph-level `capacity` and `max_vehicles`
values. Customer nodes require `node_type="customer"` and a nonnegative
`demand`; depot nodes require `node_type="depot"`. Travel edges require a
finite, nonnegative `weight`. Optional `max_distance` and
`greedy_max_distance` graph values limit priced and initial routes.

## Per-iteration controller

Pass `controller=` to `CVRP` to select `pricing_max_labels` and
`max_columns_per_iteration` once per CG iteration. The controller implements
`select_parameters(observation)` and returns `CGIterationAction` (or a mapping
with the same two fields). Pricing uses the true current master duals; dual
stabilization and `alpha` are intentionally not part of the action space.

`MONTE_CARLO_CG_PARAMETER_ACTIONS` supplies the 49 combinations of columns `(50, 100, 200, 350, 550, 700, 1000)` and labels `(25,000, 50,000, 100,000, 200,000, 400,000, 800,000, no limit)`. `MONTE_CARLO_CG_ACTIONS` also contains `TERMINATE_ACTION`, but termination is available only in the last three remaining-time states: `20-10`, `10-5`, and `5-0` seconds. The policy state contains only this remaining compute-time bin; previous pricing time and dual changes are excluded. `None` represents no label-count cutoff.

The sparse terminal reward is the percentage improvement of the final restricted integer-master objective over the initial greedy objective. After five minutes of total solve time, the reward is multiplied by `0.9` for every complete additional 15-second interval. The result exposes `greedy_objective`, `elapsed_seconds`, `reward`, and `termination_state`.

Mutable episode state belongs to the `CVRP` instance: its previous dual,
previous objective and pricing summary, last action, current column count,
cumulative pricing time, and termination state. `MonteCarloCGController`
converts each immutable `CGIterationState` into the standard hashable state or
uses a caller-supplied encoder. The generic agent keeps only learning state.
