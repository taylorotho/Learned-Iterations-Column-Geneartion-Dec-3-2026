"""A small, environment-independent Monte Carlo control template.

The agent is intended for discrete decisions such as choosing how many columns
to add during a column-generation iteration.  A state and an action may be any
hashable Python value.
"""
from __future__ import annotations

"""

Psuedocode
Initialize Q(state, action) = 0
  Initialize visit_count(state, action) = 0

  For each episode:
      Generate an episode using an epsilon-greedy policy
      Store each (state, action, reward)

      return = 0

      For each step in reverse order:
          return = reward + return

          If (state, action) has not appeared earlier in the episode:
              visit_count(state, action) += 1

              Q(state, action) +=
                  (return - Q(state, action))
                  / visit_count(state, action)

      Update the policy:
          Usually choose the action with the largest Q value
          Occasionally choose a random action for exploration

  For this project, an action contains:
  (pricing_max_labels, max_columns_per_iteration)"""


from dataclasses import dataclass
from enum import Enum
import math
import random
from typing import Callable, Generic, Hashable, Protocol, Sequence, TypeVar
from cg_controller import (
    CGAction,
    CGIterationAction,
    CGIterationState,
    TERMINATE_ACTION,
)


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)

MAX_COLUMNS_PER_ITERATION_ACTIONS = (50, 100, 200, 350, 550, 700, 1_000)
MAX_LABELS_PER_ITERATION_ACTIONS = (
    25_000, 50_000, 100_000, 200_000, 400_000, 800_000, None,
)
MONTE_CARLO_CG_PARAMETER_ACTIONS = tuple(
    CGIterationAction(
        pricing_max_labels=max_labels,
        max_columns_per_iteration=max_columns,
    )
    for max_columns in MAX_COLUMNS_PER_ITERATION_ACTIONS
    for max_labels in MAX_LABELS_PER_ITERATION_ACTIONS
)
MONTE_CARLO_CG_ACTIONS: tuple[CGAction, ...] = (
    *MONTE_CARLO_CG_PARAMETER_ACTIONS,
    TERMINATE_ACTION,
)


class RemainingPricingTimeBin(Enum):
    """ESPRC time remaining in the fixed 60-second episode budget."""

    SECONDS_60_50 = "60-50"
    SECONDS_50_40 = "50-40"
    SECONDS_40_30 = "40-30"
    SECONDS_30_20 = "30-20"
    SECONDS_20_10 = "20-10"
    SECONDS_10_5 = "10-5"
    SECONDS_5_0 = "5-0"


@dataclass(frozen=True)
class MonteCarloCGState:
    """Discrete CG state containing only the remaining compute-time bin."""

    remaining_pricing_time: RemainingPricingTimeBin


def discretize_remaining_pricing_time(seconds: float) -> RemainingPricingTimeBin:
    """Discretize remaining budget, assigning exact bounds to the lower bin."""
    if not math.isfinite(seconds):
        raise ValueError("remaining pricing time must be finite")
    seconds = min(60.0, max(0.0, seconds))
    boundaries = (
        (50.0, RemainingPricingTimeBin.SECONDS_60_50),
        (40.0, RemainingPricingTimeBin.SECONDS_50_40),
        (30.0, RemainingPricingTimeBin.SECONDS_40_30),
        (20.0, RemainingPricingTimeBin.SECONDS_30_20),
        (10.0, RemainingPricingTimeBin.SECONDS_20_10),
        (5.0, RemainingPricingTimeBin.SECONDS_10_5),
    )
    for lower_bound, result in boundaries:
        if seconds > lower_bound:
            return result
    return RemainingPricingTimeBin.SECONDS_5_0



def encode_monte_carlo_cg_state(
    observation: CGIterationState,
) -> MonteCarloCGState:
    """Encode only the compute time remaining in the pricing budget."""
    return MonteCarloCGState(
        remaining_pricing_time=discretize_remaining_pricing_time(
            observation.remaining_pricing_seconds
        )
    )


TERMINATE_REMAINING_TIME_BINS = frozenset(
    {
        RemainingPricingTimeBin.SECONDS_20_10,
        RemainingPricingTimeBin.SECONDS_10_5,
        RemainingPricingTimeBin.SECONDS_5_0,
    }
)

def monte_carlo_cg_actions_for_state(
    state: MonteCarloCGState,
) -> tuple[CGAction, ...]:
    """Add termination only to the final three remaining-time states."""
    if state.remaining_pricing_time in TERMINATE_REMAINING_TIME_BINS:
        return MONTE_CARLO_CG_ACTIONS
    return MONTE_CARLO_CG_PARAMETER_ACTIONS

@dataclass(frozen=True)
class Transition(Generic[State, Action]):
    """One sampled transition; reward is observed after taking action."""

    state: State
    action: Action
    reward: float


class EpisodicEnvironment(Protocol[State, Action]):
    """Generic environment interface for ``MonteCarloAgent.train``.

    The CVRP integration does not implement this protocol. ``CVRP.solve`` owns
    its iteration loop and reports the finished trajectory through
    ``MonteCarloCGController.complete_episode`` instead.
    """

    def reset(self) -> State:
        """Start a new episode and return its initial state."""

    def step(self, action: Action) -> tuple[State, float, bool]:
        """Return ``(next_state, reward, done)`` after an action."""


class MonteCarloAgent(Generic[State, Action]):
    """Tabular epsilon-greedy Monte Carlo control.

    By default, Q values are sample averages.  Supplying ``step_size`` changes
    the update to constant-alpha Monte Carlo, which can better track a changing
    environment.

    SIMPLE MONTE CARLO OUTLINE
    ---------------------------------------------------------------
    Start every Q(state, action) at 0.

    Repeat:
        1. Run one full episode and save each state, action, and reward.
        2. Work backward to find the total undiscounted reward after each action.
        3. For each state-action pair's first visit, average that total into Q.
        4. Usually choose the action with the largest Q; sometimes explore.

    Stop after enough episodes. The learned policy chooses the action with the
    largest Q value in each state.

    Formula for step 3:
        Q = Q + (return - Q) / number_of_visits

    Set first_visit=False to learn from every visit. Set max_steps to use a
    fixed-length episode like Homework 5.
    ---------------------------------------------------------------
    """

    def __init__(
        self,
        actions: Sequence[Action],
        *,
        epsilon: float = 0.1,
        first_visit: bool = True,
        step_size: float | None = None,
        action_provider: Callable[[State], Sequence[Action]] | None = None,
        seed: int | None = None,
    ) -> None:
        if not actions:
            raise ValueError("actions must contain at least one action")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if step_size is not None and not 0.0 < step_size <= 1.0:
            raise ValueError("step_size must be in (0, 1]")

        self.actions = tuple(actions)
        self.action_provider = action_provider
        self.epsilon = epsilon
        self.first_visit = first_visit
        self.step_size = step_size
        self._random = random.Random(seed)
        self._q: dict[State, dict[Action, float]] = {}
        self._visits: dict[tuple[State, Action], int] = {}

    @property
    def gamma(self) -> float:
        """Return the fixed undiscounted return factor."""
        return 1.0

    def q_value(self, state: State, action: Action) -> float:
        """Return Q(state, action), using zero for an unseen pair."""
        return self._q.get(state, {}).get(action, 0.0)

    def _actions_for_state(self, state: State) -> tuple[Action, ...]:
        """Return and validate the actions available in ``state``."""
        provider = getattr(self, "action_provider", None)
        actions = self.actions if provider is None else tuple(provider(state))
        if not actions:
            raise ValueError("action provider returned no actions")
        if any(action not in self.actions for action in actions):
            raise ValueError("action provider returned an unknown action")
        return tuple(actions)

    def greedy_action(self, state: State) -> Action:
        """Choose a maximum-value available action, breaking ties randomly."""
        actions = self._actions_for_state(state)
        values = [self.q_value(state, action) for action in actions]
        best_value = max(values)
        best_actions = [
            action for action, value in zip(actions, values) if value == best_value
        ]
        return self._random.choice(best_actions)

    def select_action(self, state: State, *, explore: bool = True) -> Action:
        """Choose an epsilon-greedy available action for the current state."""
        actions = self._actions_for_state(state)
        if explore and self._random.random() < self.epsilon:
            return self._random.choice(actions)
        return self.greedy_action(state)

    def update(self, episode: Sequence[Transition[State, Action]]) -> None:
        """Update action values from one complete (or truncated) episode."""

        returns = [0.0] * len(episode)
        episode_return = 0.0
        for index in range(len(episode) - 1, -1, -1):
            episode_return = episode[index].reward + episode_return
            returns[index] = episode_return

        seen: set[tuple[State, Action]] = set()
        for transition, sampled_return in zip(episode, returns):
            pair = (transition.state, transition.action)
            if self.first_visit and pair in seen:
                continue
            seen.add(pair)

            visits = self._visits.get(pair, 0) + 1
            self._visits[pair] = visits
            old_value = self.q_value(*pair)
            learning_rate = self.step_size if self.step_size is not None else 1.0 / visits
            new_value = old_value + learning_rate * (sampled_return - old_value)
            self._q.setdefault(transition.state, {})[transition.action] = new_value

    def train(
        self,
        environment: EpisodicEnvironment[State, Action],
        *,
        episodes: int,
        max_steps: int | None = None,
    ) -> list[float]:
        """Train on a generic stepwise environment.

        CVRP callers should use ``train_monte_carlo.train_monte_carlo`` because
        the column-generation solver owns and records its internal decisions.
        """

        if episodes < 0:
            raise ValueError("episodes cannot be negative")
        if max_steps is not None and max_steps <= 0:
            raise ValueError("max_steps must be positive")

        episode_rewards: list[float] = []
        for _ in range(episodes):
            state = environment.reset()
            trajectory: list[Transition[State, Action]] = []
            total_reward = 0.0
            steps = 0
            done = False

            while not done and (max_steps is None or steps < max_steps):
                action = self.select_action(state)
                next_state, reward, done = environment.step(action)
                trajectory.append(Transition(state, action, float(reward)))
                total_reward += reward
                state = next_state
                steps += 1

            self.update(trajectory)
            episode_rewards.append(total_reward)

        return episode_rewards

    def policy(self) -> dict[State, Action]:
        """Return the current greedy policy for all states encountered so far."""

        return {state: self.greedy_action(state) for state in self._q}

    def values(self) -> dict[State, dict[Action, float]]:
        """Return a defensive copy of the learned action-value table."""

        return {state: action_values.copy() for state, action_values in self._q.items()}


class MonteCarloCGController(Generic[State]):
    """Adapt an agent to solver-owned column-generation episodes.

    ``CVRP.solve`` requests actions through ``select_parameters`` and submits
    the completed trajectory through ``complete_episode``. No separate
    ``reset``/``step`` environment adapter is required.
    """

    def __init__(
        self,
        agent: MonteCarloAgent[State, CGAction],
        state_encoder: Callable[[CGIterationState], State] | None = None,
        *,
        explore: bool = True,
        learn: bool = True,
    ) -> None:
        self.agent = agent
        self.state_encoder = state_encoder or encode_monte_carlo_cg_state
        self.explore = explore
        self.learn = learn
        self.last_trajectory: list[tuple[State, CGAction]] = []

    def select_parameters(self, observation: CGIterationState) -> CGAction:
        """Encode raw CG state and ask the agent for this iteration action."""
        state = self.state_encoder(observation)
        return self.agent.select_action(state, explore=self.explore)

    def complete_episode(
        self,
        decisions: Sequence[tuple[CGIterationState, CGAction]],
        terminal_reward: float,
    ) -> None:
        """Learn from a solver-owned decision history and its terminal reward."""
        trajectory = [
            Transition(
                self.state_encoder(observation),
                action,
                float(terminal_reward) if index == len(decisions) - 1 else 0.0,
            )
            for index, (observation, action) in enumerate(decisions)
        ]
        # Store the encoded state-action pairs for inspection
        self.last_trajectory = [(t.state, t.action) for t in trajectory]
        if self.learn:
            self.agent.update(trajectory)
