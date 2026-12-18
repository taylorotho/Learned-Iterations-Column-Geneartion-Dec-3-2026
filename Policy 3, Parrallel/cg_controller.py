"""Controller boundary and immutable state objects for column generation.

The column-generation solver owns the mutable episode state. Controllers
(including reinforcement-learning adapters) receive an immutable snapshot and
return the two parameters that may change for the next pricing call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable, Mapping, Protocol


@dataclass(frozen=True)
class CGIterationAction:
    """Parameters selected for one column-generation iteration."""

    pricing_max_labels: int | None
    max_columns_per_iteration: int

    def __post_init__(self) -> None:
        label_limit = self.pricing_max_labels
        if label_limit is not None and (
            isinstance(label_limit, bool)
            or not isinstance(label_limit, int)
            or label_limit < 1
        ):
            raise ValueError("pricing_max_labels must be a positive integer or None")
        column_limit = self.max_columns_per_iteration
        if (
            isinstance(column_limit, bool)
            or not isinstance(column_limit, int)
            or column_limit < 1
        ):
            raise ValueError("max_columns_per_iteration must be a positive integer")

    @property
    def max_labels_per_iteration(self) -> int | None:
        """RL-facing alias; ``None`` means no label-count cutoff."""
        return self.pricing_max_labels


@dataclass(frozen=True)
class CGTerminationAction:
    """Stop column generation and solve the current restricted integer master."""


TERMINATE_ACTION = CGTerminationAction()
CGAction = CGIterationAction | CGTerminationAction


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
    dual_history: tuple[CGDualVector, ...]
    previous_pricing: CGPricingSummary | None
    last_action: CGAction | None
    cumulative_pricing_seconds: float = 0.0
    remaining_pricing_seconds: float = 60.0


class CGIterationController(Protocol):
    """Structural interface implemented by fixed and learned controllers."""

    def select_parameters(
        self, observation: CGIterationState
    ) -> CGAction | Mapping[str, object]:
        """Choose parameters for the current pricing iteration."""


@dataclass(frozen=True)
class FixedCGController:
    """Backward-compatible controller returning one action every iteration."""

    action: CGIterationAction

    def select_parameters(self, observation: CGIterationState) -> CGIterationAction:
        del observation
        return self.action


def validated_action(value: object) -> CGAction:
    """Convert a controller result to a validated action."""

    if isinstance(value, (CGIterationAction, CGTerminationAction)):
        return value
    if isinstance(value, Mapping):
        if value.get("terminate") is True:
            if len(value) != 1:
                raise ValueError(
                    "termination action must contain only terminate=True"
                )
            return TERMINATE_ACTION
        missing = {
            "pricing_max_labels",
            "max_columns_per_iteration",
        } - value.keys()
        if missing:
            raise ValueError(
                "controller action is missing: " + ", ".join(sorted(missing))
            )
        return CGIterationAction(
            pricing_max_labels=value["pricing_max_labels"],
            max_columns_per_iteration=value["max_columns_per_iteration"],
        )
    raise TypeError(
        "controller must return CGIterationAction, CGTerminationAction, "
        "a mapping with terminate=True, or a mapping with pricing_max_labels "
        "and max_columns_per_iteration"
    )
