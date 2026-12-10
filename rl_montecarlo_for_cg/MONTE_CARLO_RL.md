# General Monte Carlo RL agent

`monte_carlo_rl.py` is a reusable tabular Monte Carlo control template. Its
class docstring contains pseudocode based on the first-visit Monte Carlo method
from Homework 5.

To connect it to column generation, define:

- **State:** the binned preceding-iteration pricing time, normalized L1 change
  between consecutive master-dual vectors, and remaining ESPRC time.
- **Actions:** every combination of a per-iteration column limit and label
  limit from the standard action space below.
- **Reward:** a sparse terminal reward equal to the percent improvement of the
  final restricted integer solution over the greedy solution. For each complete
  15-second interval beyond five minutes, multiply the reward by `0.9`.
- **Episode end:** the termination action, convergence, the pricing-time limit,
  or the column-generation iteration limit.

The environment only needs two methods:

```python
reset() -> state
step(action) -> (next_state, reward, done)
```

Example setup:

```python
from monte_carlo_rl import MONTE_CARLO_CG_ACTIONS, MonteCarloAgent

agent = MonteCarloAgent(
    actions=MONTE_CARLO_CG_ACTIONS,
    gamma=0.95,
    epsilon=0.10,
    first_visit=True,
    seed=0,
)

training_rewards = agent.train(column_generation_env, episodes=500, max_steps=200)
learned_policy = agent.policy()
```

The column choices are `50, 100, 200, 350, 550, 700, 1000`. The label choices
are `25,000, 50,000, 100,000, 200,000, 400,000, 800,000`, and no
label-count limit. Their Cartesian product contains 49 parameter actions. `MONTE_CARLO_CG_ACTIONS`
contains those combinations plus `TERMINATE_ACTION`, for 50 actions total. The
termination action proceeds directly to the final restricted integer master.
The unlimited label choice is represented by `None`; the cumulative 60-second
ESPRC budget still applies.

Start with sample-average updates (the default). If training conditions change
over time, pass a small constant `step_size`, such as `step_size=0.05`.

## Standard column-generation state

`encode_monte_carlo_cg_state` produces a hashable state containing the previous CG iteration pricing-time bin, normalized L1 change in customer and fleet duals, and the remaining cumulative ESPRC-time bin. The first state uses pricing `0-5`, dual change `NA`, and remaining time `60-50`.

The solver gives all ESPRC calls in one solve a shared 60-second budget. Each iteration’s true-dual ESPRC pricing call consumes that budget. Master-problem and Python overhead time are excluded.
