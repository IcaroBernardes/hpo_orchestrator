"""Stage 2, Focus: TPE rounds over the relevant parameters, until the score plateaus."""

from __future__ import annotations

import re
import zlib
from itertools import product
from pathlib import Path

import optuna
import yaml

from . import analysis as an
from .common import context, log, noise_floor
from .objective import ValidBestWilcoxonPruner, make_objective, run_round, valid_trials
from .protocol import Protocol, content_hash, lock_hash
from .report import fmt, read_json, rule, rules_table, write_json, write_report
from .space import validate_space, widen

FOCUS_KEYS = {"focus_version", "tuned", "fixed", "variants", "explore_ranges", "explore_importance"}


def load_focus_space(protocol: Protocol) -> dict:
    path = protocol.run_dir / "focus_space.yaml"
    if not path.exists():
        raise RuntimeError(f"{path} not found: run explore first (it writes the proposal you then review)")
    fs = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(fs, dict) or set(fs) != FOCUS_KEYS:
        raise ValueError(f"{path}: expected exactly the keys {sorted(FOCUS_KEYS)}")
    if not fs["tuned"]:
        raise ValueError(f"{path}: nothing to tune")
    validate_space(fs["tuned"], known=tuple(fs["fixed"]) + tuple(fs["variants"]))
    return fs


def combos(variants: dict[str, list]) -> list[dict]:
    names = list(variants)
    return [dict(zip(names, vals, strict=True)) for vals in product(*(variants[n] for n in names))] or [{}]


def label(combo: dict) -> str:
    return "-".join(f"{k}={v}" for k, v in combo.items()) or "all"


def file_safe(name: str) -> str:
    """``name`` usable as a file name on any OS; a short hash keeps altered names distinct."""
    safe = re.sub(r"[^A-Za-z0-9._=-]", "_", name)
    return safe if safe == name else f"{safe}_{zlib.crc32(name.encode()):08x}"


def _sampler(fo: dict, seed: int) -> optuna.samplers.BaseSampler:
    if fo["sampler"] == "auto":
        import optunahub  # optional extra: pip install "hpo-orchestrator[auto]"

        return optunahub.load_module("samplers/auto_sampler").AutoSampler(seed=seed)
    return optuna.samplers.TPESampler(seed=seed)


def _terminator_signal(study: optuna.Study) -> tuple[bool, str]:
    # shortcut: the hub terminator sees early-pruned trials as COMPLETE; acceptable for a secondary
    # signal, revisit if it ever becomes a primary stop rule.
    try:
        import optunahub

        term = optunahub.load_module("callbacks/terminator").Terminator()
        return bool(term.should_terminate(study)), "OptunaHub callbacks/terminator"
    except Exception as exc:  # optional signal: any failure just means "no signal"
        return False, f"terminator unavailable: {type(exc).__name__}: {exc}"


def _run_variant(protocol: Protocol, task, folds, fs: dict, combo: dict, noise: float) -> dict:
    fo, maximize = protocol["focus"], protocol.maximize
    stage = f"focus-f{fs['focus_version']}-{label(combo)}"
    state_path = protocol.run_dir / f"{file_safe(stage)}_state.json"
    st = read_json(state_path) or {"space": fs["tuned"], "segment_start": 0, "rounds": [], "done": False,
                                   "stop_reason": None, "recommendation": None}
    fixed = {**fs["fixed"], **combo}
    pruner = (ValidBestWilcoxonPruner(fo["pruner_p_threshold"]) if fo["use_pruner"]
              else optuna.pruners.NopPruner())
    while not st["done"]:
        r, seg, space = len(st["rounds"]), st["segment_start"], st["space"]
        name = protocol.study_name(stage, seg)
        study = optuna.create_study(study_name=name, storage=protocol.storage, direction=protocol["direction"],
                                    pruner=pruner, load_if_exists=True)
        # A fresh seed per rebuild (round or resume), so a restarted stream never redraws earlier configurations.
        study.sampler = _sampler(fo, fo["seed"] * 1_000_003 + len(study.trials))
        if seg > 0 and not study.trials:  # new space: seed it with the best earlier configurations
            prev = valid_trials(optuna.load_study(study_name=protocol.study_name(stage, st["rounds"][-1]["segment"]),
                                                  storage=protocol.storage).get_trials(deepcopy=False))
            for t in an.top_trials(prev, 1.0, maximize)[: fo["top_k"]]:
                study.enqueue_trial({p: t.params[p] for p in space if p in t.params}, skip_if_exists=True)
        n_failed = run_round(study, make_objective(task, folds, protocol["folds"]["n_folds"], space, fixed,
                                                   fo["trial_seeds"], {}, fo["lambda_std"], maximize,
                                                   fo["use_pruner"]),
                             (r - seg + 1) * fo["trials_per_round"], fo["trials_per_round"])
        all_trials = study.get_trials(deepcopy=False)
        trials = valid_trials(all_trials)
        if not trials:
            raise RuntimeError(f"{name}: no valid trials (all failed or were pruned early); check the Task")
        ranked_trials = an.top_trials(trials, 1.0, maximize)
        top = ranked_trials[: fo["top_k"]]
        med = an.median_goodness(top, maximize)
        rules = {}
        k = fo["plateau_rounds"]
        if len(st["rounds"]) >= k:
            gain = med - st["rounds"][-k]["top_k_median"]
            rules["plateau"] = rule(gain <= noise, gain, noise,
                                    f"top-{fo['top_k']} median improvement over {k} round(s)")
        else:
            rules["plateau"] = rule(False, None, noise, f"needs {k} earlier round(s)")
        if fo["terminator"]:
            fired, note = _terminator_signal(study)
            rules["terminator"] = rule(fired, fired, "OptunaHub terminator", note)

        best = top[0]
        # Edge rule over the top-k trials, not one trial: a single noisy best value must not widen a range
        # or send the user back to Explore.
        fracs = an.edge_fractions(top, space, list(space), fo["edge_band"])
        edge_hits, far = [], []
        for p, f in fracs.items():
            for side in ("low", "high"):
                if f[side] <= fo["edge_max_fraction"]:
                    continue
                bound = fs["explore_ranges"][p][side]
                at_bound = space[p][side] <= bound if side == "low" else space[p][side] >= bound
                (far if at_bound else edge_hits).append([p, side])
        rules["top_inside_range"] = rule(not edge_hits and not far,
                                         {"fractions": fracs, "near_edge": edge_hits, "at_explore_bound": far},
                                         {"band": fo["edge_band"], "max_fraction": fo["edge_max_fraction"]})

        contradiction = None
        if len(space) >= 3:
            imp = an.importances(trials, protocol["direction"], protocol["explore"]["top_quantile"])["top"]
            rho = an.spearman(imp, fs["explore_importance"])
            rules["agrees_with_explore"] = rule(not rho < fo["importance_spearman_min"], rho,
                                                fo["importance_spearman_min"], "Spearman of importances vs Explore")
            if rho < fo["importance_spearman_min"]:
                contradiction = rho
        n_pruned = sum(t.user_attrs.get("pruned_early", False) for t in all_trials)
        ev = {"round": r, "segment": seg, "study": name, "n_trials": len(all_trials), "n_valid": len(trials),
              "n_pruned_early": n_pruned, "n_failed": n_failed, "top_k_median": med, "best_value": best.value,
              "best_config": best.user_attrs["config"], "rules": rules, "changes": []}
        if far:
            st.update(done=True, stop_reason=f"best value at the edge of Explore's range for {far}",
                      recommendation="return to Explore: the best region may lie outside what Explore searched")
        elif contradiction is not None:
            st.update(done=True, recommendation="return to Explore",
                      stop_reason=f"Focus importance ranking contradicts Explore (Spearman {contradiction:.3g})")
        elif edge_hits:
            new_space = {p: dict(s) for p, s in space.items()}
            for p, side in edge_hits:
                wider = widen(new_space[p], side, fo["widen_factor"])
                bound = fs["explore_ranges"][p][side]
                if wider:
                    wider[side] = max(wider[side], bound) if side == "low" else min(wider[side], bound)
                    ev["changes"].append(f"widen {p} {side}: [{new_space[p]['low']}, {new_space[p]['high']}] -> "
                                         f"[{wider['low']}, {wider['high']}]")
                    new_space[p] = wider
            st.update(space=new_space, segment_start=r + 1)
            if r + 1 >= fo["max_rounds"]:
                st.update(done=True, stop_reason=f"budget cap: {fo['max_rounds']} rounds (last round widened a range)")
        elif rules["plateau"]["holds"]:
            st.update(done=True, stop_reason="plateau: top-k median improved by no more than the noise floor")
        elif rules.get("terminator", {}).get("holds"):
            st.update(done=True, stop_reason="OptunaHub terminator signalled stop")
        elif r + 1 >= fo["max_rounds"]:
            st.update(done=True, stop_reason=f"budget cap: {fo['max_rounds']} rounds")
        log.info("%s round %d: %s %s", stage, r, {k: v["holds"] for k, v in rules.items()}, ev["changes"])
        st["rounds"].append(ev)
        write_json(state_path, st)
    if not (protocol.run_dir / "analysis" / file_safe(stage)).exists():
        last = optuna.load_study(study_name=protocol.study_name(stage, st["segment_start"]), storage=protocol.storage)
        an.save_plots(last, valid_trials(last.get_trials(deepcopy=False)), protocol["direction"],
                      protocol.run_dir / "analysis" / file_safe(stage), list(st["space"]),
                      protocol["explore"]["top_quantile"])
    st["stage"] = stage
    st["combo"] = combo
    return st


def run_focus(config: str | Path | Protocol) -> dict:
    protocol, task, folds = context(config)
    noise = noise_floor(protocol)["focus"]
    fs = load_focus_space(protocol)
    lock_hash(protocol.storage, f"{protocol.project}_focusspace_p{protocol.version}_f{fs['focus_version']}",
              content_hash(fs), "focus_space.yaml", "focus_version in focus_space.yaml")
    results = {label(c): _run_variant(protocol, task, folds, fs, c, noise) for c in combos(fs["variants"])}
    data = {"focus_version": fs["focus_version"], "focus_space": fs, "variants": results}
    md = ["# Focus", "", f"Focus space version {fs['focus_version']}; tuned: {', '.join(fs['tuned'])}; "
          f"fixed: {fmt(fs['fixed'])}.", "",
          "Each variant ran with the same budget and rules. Early-pruned trials are excluded from every statistic.", ""]
    for lab, st in results.items():
        last = st["rounds"][-1]
        md += [f"## Variant {lab}", "", f"**Stopped:** {st['stop_reason']}."]
        if st["recommendation"]:
            md.append(f"**Recommendation:** {st['recommendation']}.")
        md += [f"Best objective {fmt(last['best_value'])} with {fmt(last['best_config'])}.", ""]
        for rd in st["rounds"]:
            md += [f"### Round {rd['round']} ({rd['study']}: {rd['n_valid']} valid, "
                   f"{rd['n_pruned_early']} pruned early, {rd.get('n_failed', 0)} failed)", ""]
            md += rules_table(rd["rules"]) + [""] + [f"- Change: {c}" for c in rd["changes"]] + [""]
    write_report(protocol.run_dir, f"focus_f{fs['focus_version']}", data, md)
    return data
