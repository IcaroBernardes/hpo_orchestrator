"""Synthetic Task with a known answer, used by the tests.

Loss (minimize) = (log10(lr) + 3)^2            -> best lr = 1e-3, the dominant effect
                + 0.1 * (log10(weight_decay) + 4)^2   -> a weaker effect
                + variant_gap if variant == "B"       -> A beats B by far more than the noise
                + per-fold offset + Gaussian noise    -> paired comparisons matter
Dropout has no effect at all.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

from hpo_orchestrator import Task


class SyntheticTask(Task):
    def __init__(self, n_samples: int = 200, noise: float = 0.05, variant_gap: float = 0.5, fold_offset: float = 0.3):
        self.n, self.noise, self.gap, self.offset = n_samples, noise, variant_gap, fold_offset

    def development_ids(self):
        return list(range(self.n))

    def groups(self):
        return {i: i // 2 for i in range(self.n)}  # pairs of samples must share a fold

    def strata(self):
        return {i: i % 3 for i in range(self.n)}

    def _loss(self, p: dict) -> float:
        return ((math.log10(p["lr"]) + 3) ** 2 + 0.1 * (math.log10(p["weight_decay"]) + 4) ** 2
                + (self.gap if p["variant"] == "B" else 0.0))

    def _rng(self, p: dict, seed: int, salt: int) -> np.random.Generator:
        key = zlib.crc32(repr(sorted(p.items())).encode())
        return np.random.default_rng([seed, salt, key])

    def evaluate(self, params, train_ids, val_ids, seed, fidelity):
        salt = sum(val_ids)  # identifies the fold
        fold_offset = self.offset * math.sin(salt)
        noise = self.noise * fidelity.get("noise_mult", 1.0)
        return self._loss(params) + fold_offset + self._rng(params, seed, salt).normal(0, noise)

    def final_evaluate(self, params, seed):
        return self._loss(params) + self._rng(params, seed, 2**31).normal(0, self.noise)
