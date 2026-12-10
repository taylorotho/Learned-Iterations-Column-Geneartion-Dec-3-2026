"""Controller boundary and immutable state objects for column generation.

The column-generation solver owns the mutable episode state. Controllers
(including reinforcement-learning adapters) receive an immutable snapshot and
return the three parameters that may change for the next pricing call.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Hashable, Mapping, Protocol


@dataclass(frozen=True)
class CGIterationAction:
    """Parameters selected for one column-generation iteration."""

    pricing_max_labels: int
    max_columns_per_iteration: int
    alpha: float = 0.0

    def __post_init__(self) -> None:
        for name in ("pricing_max_labels", "max_columns_per_iteration"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise ValueError("alpha must be a finite number in [0, 1)")
        if not math.isfinite(self.alpha) or not 0.0 <= self.alpha < 1.0:
            raise ValueError("alpha must be a finite number in [0, 1)")


@dataclass(frozen=True)
class CGDualVector:
    """Hashable customer and fleet dual vector in solver customer order."""

    customer_duals: tuple[tuple[Hashable, float], ...]
    fleet_dual: float

    def as_dict(self) -> dict[Hashable, float]:
        return dict(self.customer_duals)


@dataclass(frozen=True)
class CGPricingSummary:
    """Small summary of the preceding iteration's pricing work."""

    exhausted: bool
    labels_created: int
    negative_route_count: int
    elapsed_seconds: float
    columns_added: int


@dataclass(frozen=True)
class CGIterationState:
    """Immutable raw solver observation supplied to a controller."""

    iteration: int
    master_objective: float
    objective_improvement: float | None
    column_count: int
    current_duals: CGDualVector
    stability_center: CGDualVector
    dual_history: tuple[CGDualVector, ...]
    previous_pricing: CGPricingSummary | None
    last_action: CGIterationAction | None


class CGIterationController(Protocol):
    """Structural interface implemented by fixed and learned controllers."""

    def select_parameters(
        self, observation: CGIterationState
    ) -> CGIterationAction | Mapping[str, object]:
        """Choose parameters for the current pricing iteration."""


@dataclass(frozen=True)
class FixedCGController:
    """Backward-compatible controller returning one action every iteration."""

    action: CGIterationAction

    def select_parameters(self, observation: CGIterationState) -> CGIterationAction:
        del observation
        return self.action


def validated_action(value: object) -> CGIterationAction:
    """Convert a controller result to a validated action."""

    if isinstance(value, CGIterationAction):
        return value
    if isinstance(value, Mapping):
        missing = {
            "pricing_max_labels",
            "max_columns_per_iteration",
            "alpha",
        } - value.keys()
        if missing:
            raise ValueError(
                "controller action is missing: " + ", ".join(sorted(missing))
            )
        return CGIterationAction(
            pricing_max_labels=value["pricing_max_labels"],
            max_columns_per_iteration=value["max_columns_per_iteration"],
            alpha=value["alpha"],
        )
    raise TypeError(
        "controller must return CGIterationAction or a mapping with "
        "pricing_max_labels, max_columns_per_iteration, and alpha"
    )
