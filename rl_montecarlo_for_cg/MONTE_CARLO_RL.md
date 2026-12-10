# General Monte Carlo RL agent

`monte_carlo_rl.py` is a reusable tabular Monte Carlo control template. Its
class docstring contains pseudocode based on the first-visit Monte Carlo method
from Homework 5.

To connect it to column generation, define:

- **State:** a hashable summary of the current iteration, such as binned dual
  stabilization, pricing time, negative-reduced-cost column count, and recent
  objective improvement.
- **Actions:** candidate numbers of columns to add, such as
  `(1, 5, 10, 25, 50)`.
- **Reward:** the performance objective to maximize. For example, combine
  objective improvement with penalties for master/pricing time.
- **Episode end:** convergence, infeasibility, or a safe iteration limit.

The environment only needs two methods:

```python
reset() -> state
step(action) -> (next_state, reward, done)
```

Example setup:

```python
from monte_carlo_rl import MonteCarloAgent

agent = MonteCarloAgent(
    actions=(1, 5, 10, 25, 50),
    gamma=0.95,
    epsilon=0.10,
    first_visit=True,
    seed=0,
)

training_rewards = agent.train(column_generation_env, episodes=500, max_steps=200)
learned_policy = agent.policy()
```

Start with sample-average updates (the default). If training conditions change
over time, pass a small constant `step_size`, such as `step_size=0.05`.
