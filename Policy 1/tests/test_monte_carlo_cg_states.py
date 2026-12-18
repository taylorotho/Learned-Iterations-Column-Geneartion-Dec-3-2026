"""Boundary tests for the standard discrete Monte Carlo CG state."""

import pytest

from cg_controller import CGDualVector, CGIterationState, CGPricingSummary
from monte_carlo_rl import (
    MonteCarloCGState,
    PricingTimeBin,
    RemainingPricingTimeBin,
    discretize_pricing_time,
    discretize_remaining_pricing_time,
    encode_monte_carlo_cg_state,
)


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0.0, PricingTimeBin.SECONDS_0_5),
        (4.999, PricingTimeBin.SECONDS_0_5),
        (5.0, PricingTimeBin.SECONDS_5_10),
        (10.0, PricingTimeBin.SECONDS_10_15),
        (15.0, PricingTimeBin.SECONDS_15_20),
        (20.0, PricingTimeBin.SECONDS_20_30),
        (30.0, PricingTimeBin.SECONDS_30_40),
        (40.0, PricingTimeBin.SECONDS_40_50),
        (50.0, PricingTimeBin.SECONDS_50_60),
        (60.0, PricingTimeBin.SECONDS_60_PLUS),
    ],
)
def test_pricing_time_boundaries(seconds, expected):
    assert discretize_pricing_time(seconds) is expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (60.0, RemainingPricingTimeBin.SECONDS_60_50),
        (50.001, RemainingPricingTimeBin.SECONDS_60_50),
        (50.0, RemainingPricingTimeBin.SECONDS_50_40),
        (40.0, RemainingPricingTimeBin.SECONDS_40_30),
        (30.0, RemainingPricingTimeBin.SECONDS_30_20),
        (20.0, RemainingPricingTimeBin.SECONDS_20_10),
        (10.0, RemainingPricingTimeBin.SECONDS_10_0),
        (0.0, RemainingPricingTimeBin.SECONDS_10_0),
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


def test_initial_state_uses_zero_pricing_time_and_full_budget():
    current = CGDualVector((("a", 2.0),), -1.0)

    state = encode_monte_carlo_cg_state(observation(current=current))

    assert state == MonteCarloCGState(
        PricingTimeBin.SECONDS_0_5,
        RemainingPricingTimeBin.SECONDS_60_50,
    )


def test_encoder_uses_total_previous_iteration_pricing_time():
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

    assert state.pricing_time is PricingTimeBin.SECONDS_10_15
    assert state.remaining_pricing_time is RemainingPricingTimeBin.SECONDS_50_40
