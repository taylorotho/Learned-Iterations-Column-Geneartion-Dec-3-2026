"""Tests for the terminal column-generation reward."""

import pytest

from column_generation_cvrp import calculate_terminal_reward


def test_reward_is_percent_improvement_over_greedy_integer_solution():
    assert calculate_terminal_reward(100.0, 80.0, 300.0) == pytest.approx(20.0)


def test_reward_loses_ten_percent_per_complete_fifteen_seconds_after_five_minutes():
    assert calculate_terminal_reward(100.0, 80.0, 314.999) == pytest.approx(20.0)
    assert calculate_terminal_reward(100.0, 80.0, 315.0) == pytest.approx(18.0)
    assert calculate_terminal_reward(100.0, 80.0, 345.0) == pytest.approx(14.58)


def test_zero_cost_instance_has_zero_reward():
    assert calculate_terminal_reward(0.0, 0.0, 900.0) == 0.0
