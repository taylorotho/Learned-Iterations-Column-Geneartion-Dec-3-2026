"""Atomic persistence for Monte Carlo CVRP training runs.

Checkpoints use pickle because tabular states and actions may be arbitrary
hashable Python objects. Only load checkpoint files from trusted sources.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import pickle
import tempfile
from typing import Any

from monte_carlo_rl import MonteCarloAgent


CHECKPOINT_VERSION = 1


class _LegacyTrainingEpisode:
    """Attribute container for checkpoints pickled from a training script.

    Older runs recorded ``TrainingEpisode`` under ``__main__``, which is not a
    stable import path. The checkpoint's completed-episode summaries are kept
    intact on this compatibility type; evaluation only consumes the agent.
    """


class _CheckpointUnpickler(pickle.Unpickler):
    """Resolve the one known unstable class path in trusted checkpoints."""

    def find_class(self, module: str, name: str):
        if module == "__main__" and name == "TrainingEpisode":
            return _LegacyTrainingEpisode
        return super().find_class(module, name)


class TrainingCheckpointError(ValueError):
    """Raised when a checkpoint is malformed or incompatible."""


@dataclass(frozen=True)
class TrainingCheckpoint:
    """Everything required to resume a training run exactly."""

    total_episodes: int
    start_seed: int
    epsilon_start: float
    epsilon_end: float
    epsilon_decay_fraction: float
    first_visit: bool
    step_size: float | None
    solver_options: dict[str, object]
    agent: MonteCarloAgent
    completed_episodes: tuple[Any, ...]
    version: int = CHECKPOINT_VERSION


def save_training_checkpoint(
    path: str | os.PathLike[str],
    checkpoint: TrainingCheckpoint,
) -> Path:
    """Atomically write ``checkpoint`` and return its normalized path."""
    target = Path(path).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            pickle.dump(checkpoint, temporary, protocol=pickle.HIGHEST_PROTOCOL)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, target)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return target


def load_training_checkpoint(
    path: str | os.PathLike[str],
) -> TrainingCheckpoint:
    """Load a trusted checkpoint and validate its basic compatibility."""
    source = Path(path).expanduser()
    with source.open("rb") as checkpoint_file:
        checkpoint = _CheckpointUnpickler(checkpoint_file).load()
    if not isinstance(checkpoint, TrainingCheckpoint):
        raise TrainingCheckpointError("file is not a Monte Carlo training checkpoint")
    if checkpoint.version != CHECKPOINT_VERSION:
        raise TrainingCheckpointError(
            f"unsupported checkpoint version {checkpoint.version}; "
            f"expected {CHECKPOINT_VERSION}"
        )
    if not isinstance(checkpoint.agent, MonteCarloAgent):
        raise TrainingCheckpointError("checkpoint does not contain a MonteCarloAgent")
    if len(checkpoint.completed_episodes) > checkpoint.total_episodes:
        raise TrainingCheckpointError(
            "checkpoint has more completed episodes than its training target"
        )
    return checkpoint
