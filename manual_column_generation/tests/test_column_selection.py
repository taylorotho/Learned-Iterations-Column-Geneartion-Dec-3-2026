"""Tests for spreading introduced columns across eligible reduced costs."""

import pytest

pytest.importorskip("networkx")
pytest.importorskip("gurobipy")

from column_generation_cvrp import _select_spread_candidates


def candidates(*reduced_costs):
    return [
        (f"signature-{index}", f"route-{index}", reduced_cost)
        for index, reduced_cost in enumerate(reduced_costs)
    ]


def selected_costs(pool, count):
    return [
        candidate[2]
        for candidate in _select_spread_candidates(pool, count)
    ]


def test_selection_is_spread_across_reduced_cost_range():
    pool = candidates(-10.0, -9.0, -8.0, -4.0, -3.0, -1.0)

    assert selected_costs(pool, 3) == [-10.0, -4.0, -1.0]


def test_selection_is_unique_and_breaks_distance_ties_toward_lower_cost():
    pool = candidates(-10.0, -6.0, -4.0, -1.0)

    selected = _select_spread_candidates(pool, 3)

    assert [candidate[2] for candidate in selected] == [-10.0, -6.0, -1.0]
    assert len({candidate[0] for candidate in selected}) == 3


def test_repeated_reduced_costs_select_distinct_candidates_deterministically():
    pool = candidates(-5.0, -5.0, -1.0)

    selected = _select_spread_candidates(pool, 2)

    assert selected == [pool[0], pool[2]]


def test_selection_uses_all_candidates_when_limit_exceeds_pool():
    pool = candidates(-7.0, -3.0, -1.0)

    selected = _select_spread_candidates(pool, 50)

    assert len(selected) == len(pool)
    assert set(selected) == set(pool)


def test_single_selection_uses_minimum_reduced_cost():
    pool = candidates(-7.0, -3.0, -1.0)

    assert selected_costs(pool, 1) == [-7.0]


def test_empty_candidate_pool_returns_no_selection():
    assert _select_spread_candidates([], 5) == []
