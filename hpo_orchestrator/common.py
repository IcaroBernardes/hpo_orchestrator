"""Shared setup for stage commands, and the noise-floor stage."""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import optuna

from .folds import ensure_folds
from .objective import aggregate, evaluate_config
from .protocol import Protocol, load_protocol
from .report import fmt, read_json, write_report
from .task import Task, load_task

log = logging.getLogger("hpo_orchestrator")


def context(config: str | Path | Protocol, need_folds: bool = True) -> tuple[Protocol, Task, dict | None]:
    """Load (and lock) the protocol, import the Task, load or create the saved folds."""
    protocol = config if isinstance(config, Protocol) else load_protocol(config)
    log.info("optuna %s | project %s | protocol v%s", optuna.__version__, protocol.project, protocol.version)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    task = load_task(protocol["task"], protocol.data.get("task_kwargs"))
    folds = None
    if need_folds:
        f = protocol["folds"]
        folds = ensure_folds(task, protocol.resolve(f["path"]), f["n_folds"], f["seed"])
    return protocol, task, folds


def noise_floor(protocol: Protocol) -> dict:
    nf = read_json(protocol.run_dir / "noise_floor_report.json")
    if nf is None:
        raise RuntimeError("no noise floor for this protocol version: run the noise-floor command first")
    return nf["noise"]


def run_noise_floor(config: str | Path | Protocol) -> dict:
    """Run the reference configuration over several seeds and all folds; store the score spread."""
    protocol, task, folds = context(config)
    done = read_json(protocol.run_dir / "noise_floor_report.json")
    if done is not None:
        log.info("noise floor already measured for this protocol version; not re-running")
        return done
    n_folds, seeds = protocol["folds"]["n_folds"], protocol["noise_floor"]["seeds"]
    if len(seeds) < 2:
        raise ValueError("noise_floor.seeds needs at least two seeds")
    ex, fo = protocol["explore"], protocol["focus"]
    fidelities = {"full": {}}
    if ex["fidelity"]:
        fidelities["explore"] = ex["fidelity"]
    measured = {}
    for label, fid in fidelities.items():
        scores = evaluate_config(task, protocol["reference_config"], folds, n_folds, seeds, fid)
        by_seed = [[scores[(s, f)] for f in range(n_folds)] for s in seeds]
        means = [float(np.mean(v)) for v in by_seed]
        penalized = [aggregate(v, fo["lambda_std"], protocol.maximize) for v in by_seed]
        measured[label] = {"per_seed_mean": means, "per_seed_penalized": penalized,
                           "std_mean": float(np.std(means, ddof=1)), "std_penalized": float(np.std(penalized, ddof=1))}
    explore_src = measured.get("explore", measured["full"])
    # A trial averages over its trial_seeds, so its spread shrinks by sqrt(number of seeds).
    noise = {"explore": explore_src["std_mean"] / math.sqrt(len(ex["trial_seeds"])),
             "focus": measured["full"]["std_penalized"] / math.sqrt(len(fo["trial_seeds"]))}
    if min(noise.values()) == 0:
        log.warning("noise floor is zero: the Task looks deterministic, so tie and plateau rules become strict")
    data = {"reference_config": protocol["reference_config"], "seeds": seeds, "measured": measured, "noise": noise}
    md = ["# Noise floor", "",
          f"Reference configuration: {fmt(protocol['reference_config'])}",
          f"Seeds: {seeds}, all {n_folds} saved folds.", ""]
    for label, m in measured.items():
        md.append(f"- {label} fidelity: mean score per seed {fmt(m['per_seed_mean'])}; "
                  f"std {fmt(m['std_mean'])} (penalized objective std {fmt(m['std_penalized'])})")
    md += ["", f"Noise floor used by Explore rules: **{fmt(noise['explore'])}**; "
           f"by Focus rules: **{fmt(noise['focus'])}**",
           "(std across seeds, divided by the square root of the number of seeds each trial averages over)."]
    write_report(protocol.run_dir, "noise_floor", data, md)
    return data
