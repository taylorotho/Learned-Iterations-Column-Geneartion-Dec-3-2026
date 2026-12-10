"""Tests for connecting the generic Monte Carlo agent to CG control."""

from cg_controller import (
    CGDualVector,
    CGIterationAction,
    CGIterationState,
)
from monte_carlo_rl import MonteCarloAgent, MonteCarloCGController


def test_adapter_encodes_solver_state_and_returns_agent_action():
    action = CGIterationAction(100, 5, 0.25)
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
        stability_center=duals,
        dual_history=(duals,),
        previous_pricing=None,
        last_action=None,
    )

    assert controller.select_parameters(observation) == action
