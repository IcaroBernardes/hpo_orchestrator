"""Cross-validated objective, per-instance reporting for WilcoxonPruner, and the top-trial filter."""

from __future__ import annotations

import math
import random
from collections.abc import Hashable
from typing import Any

import numpy as np
import optuna

from .folds import split
from .space import suggest
from .task import Task, split_score


def aggregate(scores: list[float], lam: float, maximize: bool) -> float:
    """mean - lam*std for a score to maximize, mean + lam*std for a loss. lam=0 gives the plain mean."""
    mean, std = float(np.mean(scores)), float(np.std(scores))
    return mean - lam * std if maximize else mean + lam * std


def instances(n_seeds: int, n_folds: int) -> list[tuple[int, int, int]]:
    """(instance_id, seed_index, fold). Instance IDs mean the same thing in every trial, as the pruner needs."""
    return [(s * n_folds + f, s, f) for s in range(n_seeds) for f in range(n_folds)]


def evaluate_config(task: Task, params: dict, folds: dict[Hashable, int], n_folds: int,
                    seeds: list[int], fidelity: dict) -> dict[tuple[int, int], float]:
    """Score one configuration on every (seed, fold) pair. Used by noise floor and Confirm."""
    out = {}
    for _, s, f in instances(len(seeds), n_folds):
        train, val = split(folds, f)
        score = split_score(task.evaluate(dict(params), train, val, seeds[s], dict(fidelity)))[0]
        if not math.isfinite(score):  # would silently poison the noise floor or the Confirm ranking
            raise RuntimeError(f"the Task returned {score}, not a finite score, for {params} (seed {seeds[s]}, "
                               f"fold {f}); fix the Task before running this stage")
        out[(seeds[s], f)] = score
    return out


def make_objective(task: Task, folds: dict[Hashable, int], n_folds: int, space: dict, fixed: dict[str, Any],
                   seeds: list[int], fidelity: dict, lam: float, maximize: bool, prune: bool):
    def objective(trial: optuna.Trial) -> float:
        params = suggest(trial, space, fixed)
        trial.set_user_attr("config", params)
        order = instances(len(seeds), n_folds)
        random.Random(trial.number).shuffle(order)  # so the search can't overfit the instances evaluated first
        scores: dict[int, float] = {}
        extras: dict[str, dict] = {}
        pruned = False
        for iid, s, f in order:
            train, val = split(folds, f)
            score, extra = split_score(task.evaluate(dict(params), train, val, seeds[s], dict(fidelity)))
            scores[iid] = score
            if extra:
                extras[str(iid)] = extra
            if not math.isfinite(score):
                break  # the trial fails below; no point spending more instances on it
            if prune:
                trial.report(score, step=iid)
                if len(scores) < len(order) and trial.should_prune():
                    # WilcoxonPruner docs: return the partial mean instead of raising, to help the sampler.
                    # The trial is then stored COMPLETE, so it is marked and excluded from all top-trial use.
                    pruned = True
                    break
        trial.set_user_attr("pruned_early", pruned)
        trial.set_user_attr("n_instances_evaluated", len(scores))
        trial.set_user_attr("instance_scores", {str(k): v for k, v in scores.items()})
        if extras:
            trial.set_user_attr("instance_metrics", extras)
        return aggregate(list(scores.values()), lam, maximize)

    return objective


def run_round(study: optuna.Study, objective, target: int, max_failures: int) -> int:
    """Run trials until ``study`` holds ``target`` sampled, completed trials; return how many failed.

    Trials left RUNNING by a crash are marked FAIL first. Queued (enqueued) configurations run first and
    don't count toward ``target``, so every round gets its full number of newly sampled trials. Failed
    trials are replaced, until this call has seen ``max_failures`` of them: then the round stops short,
    so a Task that always fails cannot loop forever.
    """
    state = optuna.trial.TrialState
    for t in study.get_trials(deepcopy=False, states=(state.RUNNING,)):
        study.tell(t.number, state=state.FAIL)
    def n_fail() -> int:
        return sum(t.state == state.FAIL for t in study.get_trials(deepcopy=False))

    failed, before = 0, n_fail()  # counted as a difference: a queued trial exists before it runs
    while failed < max_failures:
        trials = study.get_trials(deepcopy=False)
        sampled = sum(t.state == state.COMPLETE and "fixed_params" not in t.system_attrs for t in trials)
        need = max(target - sampled, 0) + sum(t.state == state.WAITING for t in trials)
        if not need:
            break
        study.optimize(objective, n_trials=need)
        failed = n_fail() - before
    return failed


class _ValidBestView:
    """Study view whose ``best_trial`` ignores early-pruned trials, whose partial means must not become
    the pruner's reference. Everything else is the study itself."""

    def __init__(self, study: optuna.Study):
        self._study = study

    def __getattr__(self, name: str) -> Any:
        return getattr(self._study, name)

    @property
    def best_trial(self) -> optuna.trial.FrozenTrial:
        valid = valid_trials(self._study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
        if not valid:
            raise ValueError("no valid trial yet")
        pick = max if self._study.direction == optuna.study.StudyDirection.MAXIMIZE else min
        return pick(valid, key=lambda t: t.value)


class ValidBestWilcoxonPruner(optuna.pruners.BasePruner):
    """WilcoxonPruner that compares against the best trial evaluated on every instance.

    Checked against Optuna 5.1 source: WilcoxonPruner.prune reads only ``study.best_trial`` and
    ``study.direction`` from the study, so the view above is all it needs.
    """

    def __init__(self, p_threshold: float):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            self._inner = optuna.pruners.WilcoxonPruner(p_threshold=p_threshold)

    def prune(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> bool:
        return self._inner.prune(_ValidBestView(study), trial)  # type: ignore[arg-type]


def valid_trials(trials: list[optuna.trial.FrozenTrial]) -> list[optuna.trial.FrozenTrial]:
    """Completed, finite, and not pruned early. Every top-trial statistic must start from this."""
    return [t for t in trials
            if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None
            and math.isfinite(t.value) and not t.user_attrs.get("pruned_early", False)]
