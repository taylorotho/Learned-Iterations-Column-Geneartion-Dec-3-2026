"""Boundary tests for the standard discrete Monte Carlo CG state."""

import math

import pytest

from cg_controller import CGDualVector, CGIterationState, CGPricingSummary
from monte_carlo_rl import (
    DualChangeBin,
    MonteCarloCGState,
    PricingTimeBin,
    RemainingPricingTimeBin,
    discretize_dual_change,
    discretize_pricing_time,
    discretize_remaining_pricing_time,
    encode_monte_carlo_cg_state,
    normalized_dual_change,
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
    ("change", "expected"),
    [
        (0.0, DualChangeBin.CHANGE_0_0_2),
        (0.2, DualChangeBin.CHANGE_0_2_0_4),
        (0.4, DualChangeBin.CHANGE_0_4_0_6),
        (0.6, DualChangeBin.CHANGE_0_6_0_8),
        (0.8, DualChangeBin.CHANGE_0_8_1_0),
        (1.0, DualChangeBin.CHANGE_1_0_1_5),
        (1.5, DualChangeBin.CHANGE_1_5_PLUS),
        (math.inf, DualChangeBin.CHANGE_1_5_PLUS),
    ],
)
def test_dual_change_boundaries(change, expected):
    assert discretize_dual_change(change) is expected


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


def test_initial_state_uses_na_and_full_budget():
    current = CGDualVector((("a", 2.0),), -1.0)

    state = encode_monte_carlo_cg_state(observation(current=current))

    assert state == MonteCarloCGState(
        PricingTimeBin.SECONDS_0_5,
        DualChangeBin.NA,
        RemainingPricingTimeBin.SECONDS_60_50,
    )


def test_normalized_change_includes_customer_and_fleet_duals():
    previous = CGDualVector((("a", 2.0), ("b", -1.0)), -1.0)
    current = CGDualVector((("a", 4.0), ("b", 0.0)), 0.0)

    change = normalized_dual_change(
        observation(current=current, history=(previous,))
    )

    assert change == pytest.approx(1.0)


def test_zero_previous_norm_maps_unchanged_to_zero_and_changed_to_infinity():
    zero = CGDualVector((("a", 0.0),), 0.0)
    changed = CGDualVector((("a", 1.0),), 0.0)

    assert normalized_dual_change(observation(current=zero, history=(zero,))) == 0.0
    assert math.isinf(
        normalized_dual_change(observation(current=changed, history=(zero,)))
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
    assert state.dual_change is DualChangeBin.CHANGE_0_0_2
    assert state.remaining_pricing_time is RemainingPricingTimeBin.SECONDS_50_40
