"""Importances, their stability, top-region statistics and saved plots.

All functions take trials already filtered by ``objective.valid_trials`` and drawn from one search space.
"""

from __future__ import annotations

import math
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import optuna
from optuna.importance import FanovaImportanceEvaluator, PedAnovaImportanceEvaluator, get_param_importances
from scipy.stats import spearmanr

from .space import NUMERIC, position, to_transformed, width


def mem_study(trials: list, direction: str) -> optuna.Study:
    study = optuna.create_study(direction=direction)
    for t in trials:
        study.add_trial(t)
    return study


def _importance(study: optuna.Study, evaluator) -> dict[str, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # experimental-feature warnings
        try:
            return {k: float(v) for k, v in get_param_importances(study, evaluator=evaluator).items()}
        except (ValueError, RuntimeError) as exc:  # too few trials, or a single-valued parameter
            return {"_error": str(exc)}  # type: ignore[dict-item]


def importances(trials: list, direction: str, top_quantile: float, seed: int = 0) -> dict[str, dict[str, float]]:
    """Two views: 'top' = PED-ANOVA on the top quantile; 'global' = fANOVA over all trials."""
    study = mem_study(trials, direction)
    return {"top": _importance(study, PedAnovaImportanceEvaluator(target_quantile=top_quantile)),
            "global": _importance(study, FanovaImportanceEvaluator(seed=seed))}


def importance_stability(trials: list, direction: str, top_quantile: float, n_seeds: int, n_boot: int,
                         seed: int) -> dict[str, dict[str, float]]:
    """Spread of both importance views: fANOVA over evaluator seeds (PED-ANOVA has no seed), and both
    over bootstrap resamples of the trials. Returns per parameter the mean and std of each."""
    samples: dict[str, list[dict]] = {"global_seed": [], "top_boot": [], "global_boot": []}
    study = mem_study(trials, direction)
    for s in range(n_seeds):
        samples["global_seed"].append(_importance(study, FanovaImportanceEvaluator(seed=seed + s)))
    rng = np.random.default_rng(seed)
    for b in range(n_boot):
        boot = mem_study([trials[i] for i in rng.integers(0, len(trials), len(trials))], direction)
        samples["top_boot"].append(_importance(boot, PedAnovaImportanceEvaluator(target_quantile=top_quantile)))
        samples["global_boot"].append(_importance(boot, FanovaImportanceEvaluator(seed=seed + b)))
    out: dict[str, dict[str, float]] = {}
    for view, runs in samples.items():
        runs = [r for r in runs if "_error" not in r]
        for p in sorted({k for r in runs for k in r}):
            vals = [r.get(p, 0.0) for r in runs]
            out.setdefault(p, {})[f"{view}_mean"] = float(np.mean(vals))
            out[p][f"{view}_std"] = float(np.std(vals))
    return out


def top_trials(trials: list, quantile: float, maximize: bool) -> list:
    """Best ``quantile`` fraction of trials (at least one), best first."""
    ranked = sorted(trials, key=lambda t: t.value, reverse=maximize)
    return ranked[: max(1, math.ceil(quantile * len(ranked)))]


def median_goodness(trials: list, maximize: bool) -> float:
    return float(np.median([t.value if maximize else -t.value for t in trials]))


def top_median_gain(trials: list, in_prev: list[bool], prev_median: float, quantile: float, maximize: bool,
                    confidence: float, n_boot: int, seed: int) -> tuple[float, float, float]:
    """Change of the top-quantile median goodness from the previous round's pool to the current one, with a
    bootstrap interval at ``confidence``. Returns (gain, low, high).

    With random sampling, which trials happened to land near the optimum moves this median far more than
    evaluation noise does. Resampling the current pool and recomputing both medians from the same resample
    keeps the overlap between the two pools. ``in_prev`` marks the current trials that formed the previous
    pool; when none did (the ranges changed), ``prev_median`` is used as a fixed value.
    """
    paired = any(in_prev)

    def gain(idx) -> float:
        cur = [trials[i] for i in idx]
        prev = [trials[i] for i in idx if in_prev[i]]
        if paired and not prev:
            return np.nan
        before = median_goodness(top_trials(prev, quantile, maximize), maximize) if paired else prev_median
        return median_goodness(top_trials(cur, quantile, maximize), maximize) - before

    rng = np.random.default_rng(seed)
    n = len(trials)
    boots = np.array([gain(rng.integers(0, n, n)) for _ in range(n_boot)], dtype=float)
    boots = boots[np.isfinite(boots)]
    alpha = (1 - confidence) / 2
    if not len(boots):
        return gain(range(n)), -np.inf, np.inf
    return gain(range(n)), float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def spearman(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a) & set(b) - {"_error"})
    if len(keys) < 2:
        return float("nan")
    rho = spearmanr([a[k] for k in keys], [b[k] for k in keys]).statistic
    return float(rho) if np.isfinite(rho) else float("nan")


def ranked(imp: dict[str, float]) -> list[str]:
    return [k for k, _ in sorted(((k, v) for k, v in imp.items() if k != "_error"), key=lambda kv: -kv[1])]


def edge_fractions(top: list, space: dict, params: list[str], band: float) -> dict[str, dict[str, float]]:
    """Per numeric parameter, the fraction of top trials in the outer ``band`` at each end of the range."""
    out = {}
    for p in params:
        spec = space[p]
        if spec["type"] not in NUMERIC:
            continue
        pos = [position(spec, t.params[p]) for t in top if p in t.params]
        if pos:
            out[p] = {"low": sum(x <= band for x in pos) / len(pos), "high": sum(x >= 1 - band for x in pos) / len(pos)}
    return out


def top_iqr(top: list, space: dict, params: list[str]) -> dict[str, list[float]]:
    """Interquartile range of top trials per numeric parameter, on the log scale where declared."""
    out = {}
    for p in params:
        spec = space[p]
        vals = [to_transformed(spec, t.params[p]) for t in top if p in t.params]
        if spec["type"] in NUMERIC and vals:
            out[p] = [float(np.percentile(vals, 25)), float(np.percentile(vals, 75))]
    return out


def region_shift(cur: dict[str, list[float]], prev: dict[str, list[float]], space: dict) -> dict[str, float]:
    """Largest move of either quartile since the previous round, as a fraction of the current range width."""
    return {p: max(abs(cur[p][0] - prev[p][0]), abs(cur[p][1] - prev[p][1])) / width(space[p])
            for p in cur if p in prev}


def _choice_scores(trials: list, p: str, choices: list, quantile: float, maximize: bool) -> dict:
    scores = {}
    for c in choices:
        sub = [t for t in trials if t.params.get(p) == c]
        if sub:
            scores[c] = median_goodness(top_trials(sub, quantile, maximize), maximize)
    return scores


def variant_status(trials: list, space: dict, quantile: float, noise: float, drop_margin: float,
                   maximize: bool, confidence: float, n_boot: int, seed: int,
                   params: list[str] | None = None) -> dict[str, dict[str, dict]]:
    """For each categorical: how far each choice is behind the best one, as the median of that choice's
    top quantile.

    The other parameters are sampled at random, so which choice happened to draw good values of them
    moves this gap far more than evaluation noise does. The decision therefore uses a bootstrap interval
    of the gap (resampling trials) at ``confidence``: 'dominated' if its lower end is above
    drop_margin x noise floor; 'tie' if its upper end is below the noise floor; otherwise 'undecided'.
    """
    rng = np.random.default_rng(seed)
    alpha = (1 - confidence) / 2
    out = {}
    for p, spec in space.items():
        if spec["type"] != "categorical" or (params is not None and p not in params):
            continue
        scores = _choice_scores(trials, p, spec["choices"], quantile, maximize)
        if not scores:
            continue
        best_choice = max(scores, key=scores.get)
        boots = []
        for _ in range(n_boot):
            s = _choice_scores([trials[i] for i in rng.integers(0, len(trials), len(trials))], p,
                               spec["choices"], quantile, maximize)
            boots.append({c: s[best_choice] - s[c] if best_choice in s and c in s else np.nan for c in spec["choices"]})
        status = {}
        for c in spec["choices"]:
            n = sum(t.params.get(p) == c for t in trials)
            if c == best_choice:
                status[str(c)] = {"choice": c, "gap": 0.0, "interval": [0.0, 0.0], "status": "best", "n": n}
                continue
            if c not in scores:
                status[str(c)] = {"choice": c, "gap": None, "interval": None, "status": "undecided", "n": 0}
                continue
            gaps = np.array([b[c] for b in boots], dtype=float)
            gaps = gaps[np.isfinite(gaps)]
            lo, hi = -np.inf, np.inf
            if len(gaps):
                lo, hi = float(np.quantile(gaps, alpha)), float(np.quantile(gaps, 1 - alpha))
            s = "dominated" if lo > drop_margin * noise else "tie" if hi < noise else "undecided"
            status[str(c)] = {"choice": c, "gap": scores[best_choice] - scores[c], "interval": [lo, hi],
                              "status": s, "n": n}
        out[p] = status
    return out


def save_plots(study: optuna.Study, valid: list, direction: str, out_dir: Path, top_params: list[str],
               top_quantile: float, intermediate: bool = True) -> list[str]:
    """HTML plots via optuna.visualization. Plots use valid trials only, except intermediate values
    (per-instance reports, which exist only where the pruner is used)."""
    from optuna import visualization as vis

    out_dir.mkdir(parents=True, exist_ok=True)
    mem = mem_study(valid, direction)
    jobs = {
        "importance_top": lambda: vis.plot_param_importances(
            mem, evaluator=PedAnovaImportanceEvaluator(target_quantile=top_quantile)),
        "importance_global": lambda: vis.plot_param_importances(mem, evaluator=FanovaImportanceEvaluator(seed=0)),
        "slice": lambda: vis.plot_slice(mem),
        "optimization_history": lambda: vis.plot_optimization_history(mem),
    }
    if intermediate:
        jobs["intermediate_values"] = lambda: vis.plot_intermediate_values(study)
    for a, b in combinations(top_params[:3], 2):
        jobs[f"contour_{a}__{b}"] = lambda a=a, b=b: vis.plot_contour(mem, params=[a, b])
    written = []
    for name, make in jobs.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                make().write_html(out_dir / f"{name}.html", include_plotlyjs="cdn")
                written.append(name)
            except (ValueError, RuntimeError, KeyError) as exc:
                (out_dir / f"{name}.skipped.txt").write_text(str(exc), encoding="utf-8")
    return written


INTERACTION_NOTE = ("Interactions are not judged automatically: open the contour plots and look for "
                    "diagonal or curved ridges, which mean the best value of one parameter depends on another.")
