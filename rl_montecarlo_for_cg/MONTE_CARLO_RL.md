# General Monte Carlo RL agent

`monte_carlo_rl.py` is a reusable tabular Monte Carlo control template. Its
class docstring contains pseudocode based on the first-visit Monte Carlo method
from Homework 5.

To connect it to column generation, define:

- **State:** the binned preceding-iteration pricing time and remaining ESPRC time.
- **Actions:** every combination of a per-iteration column limit and label
  limit from the standard action space below.
- **Reward:** a sparse terminal reward equal to the percent improvement of the
  final restricted integer solution over the greedy solution. For each complete
  15-second interval beyond five minutes, multiply the reward by `0.9`.
- **Episode end:** the termination action, convergence, the pricing-time limit,
  or the column-generation iteration limit.

For non-CVRP problems, the generic `MonteCarloAgent.train` method accepts a
stepwise environment with two methods:

```python
reset() -> state
step(action) -> (next_state, reward, done)
```

The CVRP integration deliberately does not implement that protocol: pausing and
restarting the solver through a second state machine would duplicate its
column-generation loop.

The CVRP solver already owns the episode trajectory and sends the sparse
terminal reward to the agent. Train over fresh solver instances with:

```python
from train_monte_carlo import train_monte_carlo

run = train_monte_carlo(
    episodes=500,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_fraction=0.6,
    start_seed=42,
    agent_seed=0,
)
training_rewards = [episode.reward for episode in run.episodes]
learned_policy = run.agent.policy()
```

The training driver fixes `gamma=1.0` and linearly decays epsilon from `1.0`
to `0.05` over the first 60% of the requested episodes, then keeps it at
`0.05`. It shares one agent and controller across episodes and constructs a
new graph and `CVRP` solver for every episode. Change the fraction with
`--epsilon-decay-fraction`; use `--solver-verbose` for detailed output.

Checkpoint a run with `--checkpoint PATH`; the default
`--checkpoint-every 1` writes atomically after every completed episode. Resume
with `--resume-from PATH` and the same training configuration. The checkpoint
restores Q-values, visit counts, epsilon, completed summaries, and the random
generator state. Checkpoints use pickle and must only be loaded from trusted
sources.

The column choices are `50, 100, 200, 350, 550, 700, 1000`. The label choices
are `25,000, 50,000, 100,000, 200,000, 400,000, 800,000`, and no
label-count limit. Their Cartesian product contains 49 parameter actions. `MONTE_CARLO_CG_ACTIONS`
contains those combinations plus `TERMINATE_ACTION`, for 50 actions total. The
termination action proceeds directly to the final restricted integer master.
The unlimited label choice is represented by `None`; the cumulative 60-second
ESPRC budget still applies.

The training driver uses a constant learning rate (step_size) of **0.1** by default, which is more robust for the sparse state-action visits and instance-to-instance variance typical of this problem. To use sample-average updates (learning rate = 1/N) instead, pass `step_size=None`.

## Standard column-generation state

`encode_monte_carlo_cg_state` produces a hashable state containing the previous CG iteration pricing-time bin and the remaining cumulative ESPRC-time bin. The first state uses pricing `0-5` and remaining time `60-50`. With 9 pricing-time bins and 6 remaining-time bins, the raw state space contains 54 combinations before reachability constraints.

The solver gives all ESPRC calls in one solve a shared 60-second budget. Each iteration’s true-dual ESPRC pricing call consumes that budget. Master-problem and Python overhead time are excluded.
