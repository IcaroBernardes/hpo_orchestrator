"""The Task interface: the only code a project writes to use the orchestrator."""

from __future__ import annotations

import importlib
import sys
from abc import ABC, abstractmethod
from collections.abc import Hashable, Mapping, Sequence
from pathlib import Path
from typing import Any

Score = float | Mapping[str, Any]


class Task(ABC):
    """Base class a project implements. The protocol file names it as ``module.path:ClassName``.

    The orchestrator passes sample IDs, never data. The Task owns all data, including the test set.

    No-leakage rule: anything learned from data (scalers, imputers, feature selection, target encoders)
    must be fitted on ``train_ids`` only, inside ``evaluate``. Fitting it on all development data first
    leaks validation information into every score and makes the whole protocol optimistic.

    Seeding rule: ``evaluate`` and ``final_evaluate`` receive a seed and must set every random seed
    they control (numpy, torch, model ``random_state`` and so on) from it, so a run is reproducible.

    Return value of ``evaluate`` / ``final_evaluate``: either a float (the score), or a mapping with a
    ``"score"`` key; its other keys are extra metrics saved on the trial. The direction (minimize or
    maximize) is set in the protocol file, not here.
    """

    @abstractmethod
    def development_ids(self) -> Sequence[Hashable]:
        """IDs of all non-test samples. Folds are built from these. Must be JSON-serializable (int or str)."""

    def groups(self) -> Mapping[Hashable, Hashable] | None:
        """Optional group key per ID. Samples sharing a key always land in the same fold."""
        return None

    def strata(self) -> Mapping[Hashable, Hashable] | None:
        """Optional stratum label per ID, used to balance fold composition."""
        return None

    @abstractmethod
    def evaluate(
        self,
        params: dict[str, Any],
        train_ids: Sequence[Hashable],
        val_ids: Sequence[Hashable],
        seed: int,
        fidelity: dict[str, Any],
    ) -> Score:
        """Train on ``train_ids`` with ``params`` and return the validation score on ``val_ids``.

        ``fidelity`` is an opaque dict from the protocol (empty means full fidelity); the Task decides
        what it means, for example fewer epochs or a data subset.
        """

    @abstractmethod
    def final_evaluate(self, params: dict[str, Any], seed: int) -> Score:
        """Train on all development data and return the test score. Only the test command calls this."""


def split_score(result: Score) -> tuple[float, dict[str, Any]]:
    """Return (score, extra_metrics) from what a Task method returned."""
    if isinstance(result, Mapping):
        if "score" not in result:
            raise ValueError("A Task returning a mapping must include a 'score' key")
        extras = {k: v for k, v in result.items() if k != "score"}
        return float(result["score"]), extras
    return float(result), {}


def load_task(spec: str, kwargs: dict[str, Any] | None = None) -> Task:
    """Import ``module.path:ClassName`` and instantiate it with ``kwargs``."""
    module_name, _, class_name = spec.partition(":")
    if not module_name or not class_name:
        raise ValueError(f"task must look like 'module.path:ClassName', got {spec!r}")
    cwd = str(Path.cwd())
    if cwd not in sys.path:  # same lookup as `python -m`, also when run via the console script
        sys.path.insert(0, cwd)
    try:
        cls = getattr(importlib.import_module(module_name), class_name)
    except ModuleNotFoundError as exc:
        raise ValueError(f"task {spec!r}: module not found ({exc}); run from the project folder or install it") from exc
    except AttributeError as exc:
        raise ValueError(f"task {spec!r}: module {module_name!r} has no class {class_name!r}") from exc
    task = cls(**(kwargs or {}))
    if not isinstance(task, Task):
        raise TypeError(f"{spec} must subclass hpo_orchestrator.Task")
    return task
