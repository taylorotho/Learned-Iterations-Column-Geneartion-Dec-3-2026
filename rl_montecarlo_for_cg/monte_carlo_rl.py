"""A small, environment-independent Monte Carlo control template.

The agent is intended for discrete decisions such as choosing how many columns
to add during a column-generation iteration.  A state and an action may be any
hashable Python value.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Callable, Generic, Hashable, Protocol, Sequence, TypeVar
from cg_controller import CGIterationAction, CGIterationState


State = TypeVar("State", bound=Hashable)
Action = TypeVar("Action", bound=Hashable)


@dataclass(frozen=True)
class Transition(Generic[State, Action]):
    """One sampled transition; reward is observed after taking action."""

    state: State
    action: Action
    reward: float


class EpisodicEnvironment(Protocol[State, Action]):
    """Minimal interface an environment must provide to ``train``."""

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
        2. Work backward to find the total discounted reward after each action.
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
        gamma: float = 1.0,
        epsilon: float = 0.1,
        first_visit: bool = True,
        step_size: float | None = None,
        seed: int | None = None,
    ) -> None:
        if not actions:
            raise ValueError("actions must contain at least one action")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")
        if step_size is not None and not 0.0 < step_size <= 1.0:
            raise ValueError("step_size must be in (0, 1]")

        self.actions = tuple(actions)
        self.gamma = gamma
        self.epsilon = epsilon
        self.first_visit = first_visit
        self.step_size = step_size
        self._random = random.Random(seed)
        self._q: dict[State, dict[Action, float]] = {}
        self._visits: dict[tuple[State, Action], int] = {}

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
        discounted_return = 0.0
        for index in range(len(episode) - 1, -1, -1):
            discounted_return = episode[index].reward + self.gamma * discounted_return
            returns[index] = discounted_return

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
        """Sample episodes, update Q, and return each episode's total reward."""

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
    """Adapt a MonteCarloAgent for the column-generation controller API."""

    def __init__(
        self,
        agent: MonteCarloAgent[State, CGIterationAction],
        state_encoder: Callable[[CGIterationState], State],
        *,
        explore: bool = True,
    ) -> None:
        self.agent = agent
        self.state_encoder = state_encoder
        self.explore = explore

    def select_parameters(self, observation: CGIterationState) -> CGIterationAction:
        """Encode raw CG state and ask the agent for this iteration action."""
        state = self.state_encoder(observation)
        return self.agent.select_action(state, explore=self.explore)
