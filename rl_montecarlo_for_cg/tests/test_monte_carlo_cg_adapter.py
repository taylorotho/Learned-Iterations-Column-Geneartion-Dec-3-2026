"""Tests for connecting the generic Monte Carlo agent to CG control."""

from cg_controller import (
    CGDualVector,
    CGIterationAction,
    CGIterationState,
)
from monte_carlo_rl import (
    MAX_COLUMNS_PER_ITERATION_ACTIONS,
    MAX_LABELS_PER_ITERATION_ACTIONS,
    MONTE_CARLO_CG_ACTIONS,
    MonteCarloAgent,
    MonteCarloCGController,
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
    assert len(MONTE_CARLO_CG_ACTIONS) == 49
    assert len(set(MONTE_CARLO_CG_ACTIONS)) == 49
    assert {
        action.max_columns_per_iteration
        for action in MONTE_CARLO_CG_ACTIONS
    } == set(MAX_COLUMNS_PER_ITERATION_ACTIONS)
    assert {
        action.max_labels_per_iteration
        for action in MONTE_CARLO_CG_ACTIONS
    } == set(MAX_LABELS_PER_ITERATION_ACTIONS)
