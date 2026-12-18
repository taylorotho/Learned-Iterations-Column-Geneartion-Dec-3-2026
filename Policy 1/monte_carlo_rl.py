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


class PricingTimeBin(Enum):
    """Elapsed ESPRC time for the preceding CG iteration."""

    SECONDS_0_5 = "0-5"
    SECONDS_5_10 = "5-10"
    SECONDS_10_15 = "10-15"
    SECONDS_15_20 = "15-20"
    SECONDS_20_30 = "20-30"
    SECONDS_30_40 = "30-40"
    SECONDS_40_50 = "40-50"
    SECONDS_50_60 = "50-60"
    SECONDS_60_PLUS = "60+"


class DualChangeBin(Enum):
    """Normalized L1 change between consecutive master dual vectors.

    This state dimension is retained for checkpoints produced before it was
    temporarily removed from the runtime model. Its names and values are part
    of the pickle compatibility contract.
    """

    NA = "NA"
    CHANGE_0_0_2 = "0-0.2"
    CHANGE_0_2_0_4 = "0.2-0.4"
    CHANGE_0_4_0_6 = "0.4-0.6"
    CHANGE_0_6_0_8 = "0.6-0.8"
    CHANGE_0_8_1_0 = "0.8-1.0"
    CHANGE_1_0_1_5 = "1.0-1.5"
    CHANGE_1_5_PLUS = "1.5+"


class RemainingPricingTimeBin(Enum):
    """ESPRC time remaining in the fixed 60-second episode budget."""

    SECONDS_60_50 = "60-50"
    SECONDS_50_40 = "50-40"
    SECONDS_40_30 = "40-30"
    SECONDS_30_20 = "30-20"
    SECONDS_20_10 = "20-10"
    SECONDS_10_0 = "10-0"


@dataclass(frozen=True)
class MonteCarloCGState:
    """Standard discrete state used by Monte Carlo CG control."""

    pricing_time: PricingTimeBin
    remaining_pricing_time: RemainingPricingTimeBin
    # Keep this last with a default so callers from the newer two-dimensional
    # API remain source-compatible. Legacy checkpoints restore it by name.
    dual_change: DualChangeBin = DualChangeBin.NA


def discretize_pricing_time(seconds: float) -> PricingTimeBin:
    """Discretize nonnegative preceding-iteration ESPRC time."""
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("pricing time must be finite and nonnegative")
    boundaries = (
        (5.0, PricingTimeBin.SECONDS_0_5),
        (10.0, PricingTimeBin.SECONDS_5_10),
        (15.0, PricingTimeBin.SECONDS_10_15),
        (20.0, PricingTimeBin.SECONDS_15_20),
        (30.0, PricingTimeBin.SECONDS_20_30),
        (40.0, PricingTimeBin.SECONDS_30_40),
        (50.0, PricingTimeBin.SECONDS_40_50),
        (60.0, PricingTimeBin.SECONDS_50_60),
    )
    for upper_bound, result in boundaries:
        if seconds < upper_bound:
            return result
    return PricingTimeBin.SECONDS_60_PLUS


def discretize_dual_change(change: float) -> DualChangeBin:
    """Discretize a nonnegative normalized L1 dual change."""
    if math.isnan(change) or change < 0:
        raise ValueError("dual change must be nonnegative")
    boundaries = (
        (0.2, DualChangeBin.CHANGE_0_0_2),
        (0.4, DualChangeBin.CHANGE_0_2_0_4),
        (0.6, DualChangeBin.CHANGE_0_4_0_6),
        (0.8, DualChangeBin.CHANGE_0_6_0_8),
        (1.0, DualChangeBin.CHANGE_0_8_1_0),
        (1.5, DualChangeBin.CHANGE_1_0_1_5),
    )
    for upper_bound, result in boundaries:
        if change < upper_bound:
            return result
    return DualChangeBin.CHANGE_1_5_PLUS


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
    )
    for lower_bound, result in boundaries:
        if seconds > lower_bound:
            return result
    return RemainingPricingTimeBin.SECONDS_10_0


def normalized_dual_change(observation: CGIterationState) -> float | None:
    """Return normalized L1 change, or ``None`` without a previous dual."""
    if not observation.dual_history:
        return None
    previous = observation.dual_history[-1]
    previous_customers = previous.as_dict()
    current_customers = observation.current_duals.as_dict()
    if previous_customers.keys() != current_customers.keys():
        raise ValueError("current and previous dual vectors have different customers")
    numerator = sum(
        abs(current_customers[node] - previous_customers[node])
        for node in current_customers
    ) + abs(observation.current_duals.fleet_dual - previous.fleet_dual)
    denominator = sum(abs(value) for value in previous_customers.values())
    denominator += abs(previous.fleet_dual)
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else math.inf
    return numerator / denominator


def encode_monte_carlo_cg_state(
    observation: CGIterationState,
) -> MonteCarloCGState:
    """Convert a raw solver observation to the standard tabular CG state."""
    previous_seconds = (
        0.0
        if observation.previous_pricing is None
        else observation.previous_pricing.elapsed_seconds
    )
    change = normalized_dual_change(observation)
    return MonteCarloCGState(
        pricing_time=discretize_pricing_time(previous_seconds),
        remaining_pricing_time=discretize_remaining_pricing_time(
            observation.remaining_pricing_seconds
        ),
        dual_change=(
            DualChangeBin.NA if change is None else discretize_dual_change(change)
        ),
    )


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
        seed: int | None = None,
    ) -> None:
        if not actions:
            raise ValueError("actions must contain at least one action")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if step_size is not None and not 0.0 < step_size <= 1.0:
            raise ValueError("step_size must be in (0, 1]")

        self.actions = tuple(actions)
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

    def greedy_action(self, state: State) -> Action:
        """Choose a maximum-value action, breaking ties randomly."""

        values = [self.q_value(state, action) for action in self.actions]
        best_value = max(values)
        best_actions = [
            action
            for action, value in zip(self.actions, values)
            if value == best_value
        ]
        return self._random.choice(best_actions)

    def select_action(self, state: State, *, explore: bool = True) -> Action:
        """Choose an epsilon-greedy action, or a greedy action for evaluation."""

        if explore and self._random.random() < self.epsilon:
            return self._random.choice(self.actions)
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
    ) -> None:
        self.agent = agent
        self.state_encoder = state_encoder or encode_monte_carlo_cg_state
        self.explore = explore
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
        self.agent.update(trajectory)
