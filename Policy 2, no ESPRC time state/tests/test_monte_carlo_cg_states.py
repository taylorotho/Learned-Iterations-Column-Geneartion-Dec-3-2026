"""Boundary tests for the remaining-time-only Monte Carlo CG state."""

import pytest

from cg_controller import CGDualVector, CGIterationState, CGPricingSummary
from monte_carlo_rl import (
    MonteCarloCGState,
    RemainingPricingTimeBin,
    discretize_remaining_pricing_time,
    encode_monte_carlo_cg_state,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (60.0, RemainingPricingTimeBin.SECONDS_60_50),
        (50.001, RemainingPricingTimeBin.SECONDS_60_50),
        (50.0, RemainingPricingTimeBin.SECONDS_50_40),
        (40.0, RemainingPricingTimeBin.SECONDS_40_30),
        (30.0, RemainingPricingTimeBin.SECONDS_30_20),
        (20.0, RemainingPricingTimeBin.SECONDS_20_10),
        (10.001, RemainingPricingTimeBin.SECONDS_20_10),
        (10.0, RemainingPricingTimeBin.SECONDS_10_5),
        (5.001, RemainingPricingTimeBin.SECONDS_10_5),
        (5.0, RemainingPricingTimeBin.SECONDS_5_0),
        (0.0, RemainingPricingTimeBin.SECONDS_5_0),
    ],
)
def test_remaining_time_boundaries(seconds, expected):
    assert discretize_remaining_pricing_time(seconds) is expected


def observation(*, current, history=(), previous_pricing=None, remaining=60.0):
    return CGIterationState(
        iteration=1,
        master_objective=1.0,
        objective_improvement=None,
        column_count=1,
        current_duals=current,
        dual_history=history,
        previous_pricing=previous_pricing,
        last_action=None,
        cumulative_pricing_seconds=60.0 - remaining,
        remaining_pricing_seconds=remaining,
    )


def test_initial_state_uses_only_the_full_remaining_budget():
    current = CGDualVector((("a", 2.0),), -1.0)

    state = encode_monte_carlo_cg_state(observation(current=current))

    assert state == MonteCarloCGState(
        RemainingPricingTimeBin.SECONDS_60_50
    )


def test_encoder_ignores_previous_pricing_and_dual_history():
    duals = CGDualVector((("a", 1.0),), 0.0)
    pricing = CGPricingSummary(True, 10, 1, 12.0, 0)

    state = encode_monte_carlo_cg_state(
        observation(
            current=duals,
            history=(duals,),
            previous_pricing=pricing,
            remaining=48.0,
        )
    )

    assert state == MonteCarloCGState(RemainingPricingTimeBin.SECONDS_50_40)

    same_remaining_time = encode_monte_carlo_cg_state(
        observation(current=duals, previous_pricing=None, remaining=48.0)
    )
    assert state == same_remaining_time
