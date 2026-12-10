"""Template Task: copy into your project, fill in the five methods, and name it in your protocol file
as ``task: your_package.your_module:MyTask``."""

from __future__ import annotations

from typing import Any

from hpo_orchestrator import Task


class MyTask(Task):
    def __init__(self, **kwargs: Any):
        # Receives `task_kwargs` from the protocol file. Load or point at your data here.
        # Keep the test set out of `development_ids`; only `final_evaluate` may touch it.
        raise NotImplementedError

    def development_ids(self):
        # Every non-test sample ID (int or str). Folds are built once from these and saved.
        raise NotImplementedError

    def groups(self):
        # Optional: {id: group_key}. Samples sharing a key always land in the same fold
        # (repeated measurements, near-duplicates, samples from one source...). Return None if not needed.
        return None

    def strata(self):
        # Optional: {id: label} to balance fold composition. Return None if not needed.
        return None

    def evaluate(self, params, train_ids, val_ids, seed, fidelity):
        # 1. Set every random seed you control from `seed`.
        # 2. Fit ALL preprocessing (scaling, imputation, feature selection) on train_ids only.
        # 3. Build and train the model from `params` (keys = your protocol's search_space names).
        # 4. `fidelity` is your protocol's explore.fidelity dict, or {} for full fidelity.
        # 5. Return the validation score as a float, or {"score": float, "other_metric": ...}.
        raise NotImplementedError

    def final_evaluate(self, params, seed):
        # Train on all development IDs with `params`, return the score on your held-out test set.
        # Called only by the single-use `test` command.
        raise NotImplementedError
