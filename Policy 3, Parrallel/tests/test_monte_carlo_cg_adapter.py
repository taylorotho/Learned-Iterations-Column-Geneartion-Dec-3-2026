"""Tests for connecting the generic Monte Carlo agent to CG control."""

from cg_controller import (
    CGDualVector,
    CGIterationAction,
    CGIterationState,
    TERMINATE_ACTION,
)
from monte_carlo_rl import (
    MAX_COLUMNS_PER_ITERATION_ACTIONS,
    MAX_LABELS_PER_ITERATION_ACTIONS,
    MONTE_CARLO_CG_ACTIONS,
    MONTE_CARLO_CG_PARAMETER_ACTIONS,
    MonteCarloAgent,
    MonteCarloCGController,
    MonteCarloCGState,
    RemainingPricingTimeBin,
    Transition,
    monte_carlo_cg_actions_for_state,
)


def test_adapter_encodes_solver_state_and_returns_agent_action():
    action = CGIterationAction(100, 5)
    agent = MonteCarloAgent([action], epsilon=0.0, seed=1)
    controller = MonteCarloCGController(
        agent,
        state_encoder=lambda observation: (observation.iteration, observation.column_count),
        explore=False,
    )
    duals = CGDualVector((("a", 2.0),), 0.0)
    observation = CGIterationState(
        iteration=3,
        master_objective=10.0,
        objective_improvement=1.0,
        column_count=7,
        current_duals=duals,
        dual_history=(duals,),
        previous_pricing=None,
        last_action=None,
    )

    assert controller.select_parameters(observation) == action


def test_standard_action_space_is_the_requested_cartesian_product():
    assert MAX_COLUMNS_PER_ITERATION_ACTIONS == (
        50, 100, 200, 350, 550, 700, 1_000,
    )
    assert MAX_LABELS_PER_ITERATION_ACTIONS == (
        25_000, 50_000, 100_000, 200_000, 400_000, 800_000, None,
    )
    assert len(MONTE_CARLO_CG_PARAMETER_ACTIONS) == 49
    assert len(MONTE_CARLO_CG_ACTIONS) == 50
    assert len(set(MONTE_CARLO_CG_ACTIONS)) == 50
    assert {
        action.max_columns_per_iteration
        for action in MONTE_CARLO_CG_PARAMETER_ACTIONS
    } == set(MAX_COLUMNS_PER_ITERATION_ACTIONS)
    assert {
        action.max_labels_per_iteration
        for action in MONTE_CARLO_CG_PARAMETER_ACTIONS
    } == set(MAX_LABELS_PER_ITERATION_ACTIONS)


def test_termination_is_available_only_in_the_last_three_time_states():
    early_bins = (
        RemainingPricingTimeBin.SECONDS_60_50,
        RemainingPricingTimeBin.SECONDS_50_40,
        RemainingPricingTimeBin.SECONDS_40_30,
        RemainingPricingTimeBin.SECONDS_30_20,
    )
    late_bins = (
        RemainingPricingTimeBin.SECONDS_20_10,
        RemainingPricingTimeBin.SECONDS_10_5,
        RemainingPricingTimeBin.SECONDS_5_0,
    )

    for time_bin in early_bins:
        actions = monte_carlo_cg_actions_for_state(MonteCarloCGState(time_bin))
        assert actions == MONTE_CARLO_CG_PARAMETER_ACTIONS
        assert TERMINATE_ACTION not in actions

    for time_bin in late_bins:
        actions = monte_carlo_cg_actions_for_state(MonteCarloCGState(time_bin))
        assert actions == MONTE_CARLO_CG_ACTIONS
        assert TERMINATE_ACTION in actions
    early_state = MonteCarloCGState(early_bins[-1])
    late_state = MonteCarloCGState(late_bins[0])
    agent = MonteCarloAgent(
        MONTE_CARLO_CG_ACTIONS,
        epsilon=0.0,
        action_provider=monte_carlo_cg_actions_for_state,
        seed=1,
    )
    agent.update(
        [
            Transition(early_state, TERMINATE_ACTION, 100.0),
            Transition(late_state, TERMINATE_ACTION, 100.0),
        ]
    )

    assert agent.greedy_action(early_state) != TERMINATE_ACTION
    assert agent.greedy_action(late_state) == TERMINATE_ACTION


def test_completed_episode_assigns_sparse_terminal_reward_and_updates_agent():
    action = CGIterationAction(100, 5)
    agent = MonteCarloAgent([action], epsilon=0.0, seed=1)
    controller = MonteCarloCGController(
        agent,
        state_encoder=lambda observation: observation.iteration,
        explore=False,
    )
    duals = CGDualVector((("a", 2.0),), 0.0)
    first = CGIterationState(1, 10.0, None, 1, duals, (), None, None)
    second = CGIterationState(2, 9.0, 1.0, 2, duals, (duals,), None, action)

    controller.complete_episode(((first, action), (second, action)), 20.0)

    assert agent.q_value(1, action) == 20.0
    assert agent.q_value(2, action) == 20.0
