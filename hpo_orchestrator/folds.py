"""Fold assignment: built once from the Task's sample IDs, saved, never re-split."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Hashable
from pathlib import Path

import numpy as np

from .task import Task


def assign_folds(ids: list[Hashable], n_folds: int, seed: int,
                 groups: dict | None = None, strata: dict | None = None) -> dict[Hashable, int]:
    """Group-aware, optionally stratified fold assignment.

    All IDs with one group key share a fold. With strata, each group takes its most common stratum and
    groups are dealt stratum by stratum to the fold holding the fewest samples of that stratum, so fold
    composition stays balanced. Larger groups are placed first; ties are broken by a seeded shuffle.
    """
    if len(set(ids)) != len(ids):
        raise ValueError("development IDs must be unique")
    members: dict[Hashable, list] = defaultdict(list)
    for i in ids:
        members[groups[i] if groups else i].append(i)
    if len(members) < n_folds:
        raise ValueError(f"{len(members)} groups cannot fill {n_folds} folds")
    rng = np.random.default_rng(seed)
    keys = list(members)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(members[k]))  # stable: shuffle order survives among equal sizes

    def stratum(k: Hashable) -> Hashable:
        return Counter(strata[i] for i in members[k]).most_common(1)[0][0] if strata else None

    per_stratum = defaultdict(lambda: np.zeros(n_folds))
    total = np.zeros(n_folds)
    out: dict[Hashable, int] = {}
    for k in keys:
        counts = per_stratum[stratum(k)]
        fold = int(np.lexsort((total, counts))[0])  # fewest of this stratum, then fewest overall
        counts[fold] += len(members[k])
        total[fold] += len(members[k])
        for i in members[k]:
            out[i] = fold
    return out


def ensure_folds(task: Task, path: Path, n_folds: int, seed: int) -> dict[Hashable, int]:
    """Load the saved fold file, or create it on first use. Refuses if the Task's IDs changed."""
    ids = list(task.development_ids())
    if len(set(ids)) != len(ids):  # also checked by assign_folds, but a saved file compares sets only
        raise ValueError("development IDs must be unique")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        folds = {i: f for i, f in saved["assignment"]}
        if set(folds) != set(ids):
            raise RuntimeError(f"{path} was built for a different set of development IDs; folds are never re-split")
        if saved["n_folds"] != n_folds:
            raise RuntimeError(f"{path} has {saved['n_folds']} folds, the protocol asks for {n_folds}")
        if "seed" in saved and saved["seed"] != seed:  # files without a seed predate the check: accepted
            raise RuntimeError(f"{path} was split with folds.seed {saved['seed']}, the protocol now says {seed}. "
                               "Folds are never re-split: restore the old seed, or point folds.path at a new file.")
        groups = task.groups()
        if groups:
            fold_of: dict[Hashable, set[int]] = defaultdict(set)
            for i in ids:
                fold_of[groups[i]].add(folds[i])
            split_groups = [g for g, fs in fold_of.items() if len(fs) > 1]
            if split_groups:
                raise RuntimeError(f"{path} splits {len(split_groups)} of the Task's current groups across folds "
                                   f"(for example {split_groups[:3]}): the groups changed after the folds were saved, "
                                   "which would leak between training and validation. Folds are never re-split: "
                                   "point folds.path at a new file under a higher protocol_version.")
        return folds
    groups, strata = task.groups(), task.strata()
    folds = assign_folds(ids, n_folds, seed, dict(groups) if groups else None, dict(strata) if strata else None)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"n_folds": n_folds, "seed": seed, "grouped": bool(groups), "stratified": bool(strata),
               "assignment": [[i, f] for i, f in folds.items()]}  # list of pairs keeps int IDs as ints
    path.write_text(json.dumps(payload), encoding="utf-8")
    return folds


def split(folds: dict[Hashable, int], fold: int) -> tuple[list, list]:
    train = [i for i, f in folds.items() if f != fold]
    val = [i for i, f in folds.items() if f == fold]
    return train, val
