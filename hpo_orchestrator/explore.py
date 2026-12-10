"""Stage 1, Explore: random-sampled rounds until the conclusions about which parameters matter settle."""

from __future__ import annotations

import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import optuna
import yaml

from . import analysis as an
from .common import context, log, noise_floor
from .objective import make_objective, run_round, valid_trials
from .protocol import Protocol
from .report import fmt, read_json, rule, rules_table, write_json, write_report
from .space import NUMERIC, is_active, narrow, widen


def _sampler(ex: dict, segment: int, n_existing: int) -> optuna.samplers.BaseSampler:
    # A sampler is rebuilt every round and on every resume. QMC continues its sequence from the study's trial
    # count, so it keeps one seed per study. RandomSampler restarts its stream, so a repeated seed would redraw
    # earlier configurations: its seed is derived from (seed, segment, trials already stored), so neither a
    # resume nor a new study holding carried-over trials replays an earlier stream (checked on Optuna 5.1).
    if ex["sampler"] == "qmc":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
            return optuna.samplers.QMCSampler(seed=ex["seed"] + segment, scramble=True,
                                              warn_independent_sampling=False)
    seed = np.random.SeedSequence([ex["seed"], segment, n_existing]).generate_state(1)[0]
    return optuna.samplers.RandomSampler(seed=int(seed))


def _evaluate_round(protocol: Protocol, trials: list, space: dict, prev: dict | None, noise: float,
                    study: str) -> dict:
    ex, maximize = protocol["explore"], protocol.maximize
    imps = an.importances(trials, protocol["direction"], ex["top_quantile"], ex["seed"])
    top_imp = imps["top"]
    order = an.ranked(top_imp)
    relevant = [p for p in order if top_imp[p] >= ex["relevance_min"]]
    top = an.top_trials(trials, ex["top_quantile"], maximize)
    rules = {}

    if prev is None or "_error" in top_imp:
        rules["importance_stable"] = rule(False, None, ex["spearman_min"], "needs a previous round")
    else:
        rho = an.spearman(top_imp, prev["importance"]["top"])
        k = ex["top_k"]
        same = set(order[:k]) == set(prev["ranked"][:k])
        rules["importance_stable"] = rule(rho >= ex["spearman_min"] and same,
                                          {"spearman": rho, "top_k_same": same, "top_k": order[:k]},
                                          {"spearman_min": ex["spearman_min"], "top_k": k})

    # Edges only on relevant parameters: by definition a top trial's value of an irrelevant parameter is noise.
    fracs = an.edge_fractions(top, space, relevant, ex["edge_band"])
    hits, blocked = [], []
    for p, f in fracs.items():
        for side in ("low", "high"):
            if f[side] > ex["edge_max_fraction"]:
                (hits if widen(space[p], side, ex["widen_factor"]) else blocked).append([p, side])
    rules["no_edge_hits"] = rule(not hits, fracs, ex["edge_max_fraction"],
                                 f"at a declared bound, cannot widen: {blocked}" if blocked else "")

    iqr = an.top_iqr(top, space, [p for p in relevant if space[p]["type"] in NUMERIC])
    if prev is None:
        rules["region_stable"] = rule(False, None, ex["region_shift_max"], "needs a previous round")
    else:
        shift = an.region_shift(iqr, prev["iqr"], space)
        rules["region_stable"] = rule(all(v < ex["region_shift_max"] for v in shift.values()), shift,
                                      ex["region_shift_max"])

    vparams = ex.get("variant_params")
    status = an.variant_status(trials, space, ex["top_quantile"], noise, ex["variant_drop_margin"], maximize,
                               ex["variant_confidence"], ex["variant_bootstrap"], ex["seed"], vparams)
    undecided = {p: [c["choice"] for c in s.values() if c["status"] == "undecided"] for p, s in status.items()}
    undecided = {p: v for p, v in undecided.items() if v}
    measured = {p: {k: c["status"] for k, c in s.items()} for p, s in status.items()}
    rules["variants_settled"] = rule(not undecided, measured,
                                     {"tie_below": noise, "dominated_above": ex["variant_drop_margin"] * noise,
                                      "interval": ex["variant_confidence"]},
                                     f"undecided: {undecided}" if undecided else "")

    med = an.median_goodness(an.top_trials(trials, ex["plateau_quantile"], maximize), maximize)
    if prev is None:
        rules["plateau"] = rule(False, None, noise, "needs a previous round")
    else:
        # The previous round's pool inside this study: its own trials, or the ones carried over into it.
        in_prev = [t.number <= prev["last_trial"] if prev["study"] == study else "carried_from" in t.user_attrs
                   for t in trials]
        gain, lo, hi = an.top_median_gain(trials, in_prev, prev["plateau_median"], ex["plateau_quantile"],
                                          maximize, ex["plateau_confidence"], ex["plateau_bootstrap"], ex["seed"])
        rules["plateau"] = rule(lo <= noise, {"gain": gain, "interval": [lo, hi]},
                                {"noise_floor": noise, "interval": ex["plateau_confidence"]},
                                "improvement of the top-quantile median (higher is better); holds unless the "
                                "whole bootstrap interval is above the noise floor")

    return {"importance": imps, "ranked": order, "relevant": relevant, "iqr": iqr, "plateau_median": med,
            "variant_status": status, "rules": rules, "all_hold": all(r["holds"] for r in rules.values()),
            "edge_hits": hits}


def _changes(space: dict, ev: dict, ex: dict) -> tuple[dict, list[str]]:
    """Allowed between-round changes: widen an edge being hit; drop a clearly dominated choice. Never narrow."""
    new, log_lines = {k: dict(v) for k, v in space.items()}, []
    for p, side in ev["edge_hits"]:
        wider = widen(new[p], side, ex["widen_factor"])
        if wider:
            log_lines.append(f"widen {p} {side}: [{new[p]['low']}, {new[p]['high']}] -> "
                             f"[{wider['low']}, {wider['high']}]")
            new[p] = wider
    for p, s in ev["variant_status"].items():
        dominated = [c["choice"] for c in s.values() if c["status"] == "dominated"]
        keep = [c for c in new[p]["choices"] if c not in dominated]
        if dominated and keep:
            log_lines.append(f"drop {p} choices {dominated}: behind the best by more than "
                             f"{ex['variant_drop_margin']} x noise floor")
            new[p]["choices"] = keep
    return new, log_lines


def _carry_over(protocol: Protocol, trials: list, src: str, dst: str, space: dict) -> int:
    """Copy ``trials`` whose choices all survive in ``space`` into study ``dst``; return how many qualify.

    Only for a change that dropped choices: numeric ranges are identical, so the pool still comes from one
    range per parameter. Already-copied trials (``carried_from``) are skipped, so a rerun adds no duplicates.
    """
    study = optuna.create_study(study_name=dst, storage=protocol.storage, direction=protocol["direction"],
                                load_if_exists=True)
    done = {t.user_attrs.get("carried_from") for t in study.get_trials(deepcopy=False)}
    keep = [t for t in trials if all(space[p]["type"] != "categorical" or v in space[p]["choices"]
                                     for p, v in t.params.items())]
    for t in keep:
        key = f"{src}#{t.number}"
        if key in done:
            continue
        dists = {p: optuna.distributions.CategoricalDistribution(space[p]["choices"])
                 if space[p]["type"] == "categorical" else d for p, d in t.distributions.items()}
        study.add_trial(optuna.trial.create_trial(params=t.params, distributions=dists, value=t.value,
                                                  user_attrs={**t.user_attrs, "carried_from": key}))
    return len(keep)


def _exit_proposal(protocol: Protocol, trials: list, space: dict, ev: dict) -> dict:
    """Relevant parameters with narrowed ranges, fixed values for the rest, surviving variants."""
    ex, maximize = protocol["explore"], protocol.maximize
    top = an.top_trials(trials, ex["top_quantile"], maximize)
    vparams = ex.get("variant_params", [])
    relevant = [p for p in ev["relevant"] if p not in vparams]
    surviving = {p: [c["choice"] for c in s.values() if c["status"] != "dominated"]
                 for p, s in ev["variant_status"].items()}
    tuned, fixed, variants = {}, {}, {}
    for p, spec in space.items():
        vals = [t.params[p] for t in top if p in t.params]
        if p in vparams:
            variants[p] = surviving.get(p, spec["choices"])
        elif p in relevant and spec["type"] in NUMERIC and vals:
            tuned[p] = narrow(spec, vals, ex["focus_margin"], spec)
        elif p in relevant and spec["type"] == "categorical" and len(surviving.get(p, spec["choices"])) > 1:
            # Choices are only judged (and dropped) for variant parameters; others keep all current choices.
            tuned[p] = {**spec, "choices": surviving.get(p, spec["choices"])}
        elif vals:
            if spec["type"] == "categorical":
                fixed[p] = Counter(vals).most_common(1)[0][0]
            else:
                m = float(np.median(vals))
                fixed[p] = int(round(m)) if spec["type"] == "int" else float(f"{m:.6g}")
    # A fixed conditional parameter whose fixed parents switch it off is dropped; tuned ones are
    # switched on or off at sampling time by `suggest`.
    for p in list(fixed):
        parents = space[p].get("when", {})
        if parents and all(q in fixed for q in parents) and not is_active(space[p], fixed):
            fixed.pop(p)
    imp = ev["importance"]["top"]
    return {"focus_version": 1, "tuned": tuned, "fixed": fixed, "variants": variants,
            "explore_ranges": {p: {"low": space[p]["low"], "high": space[p]["high"]}
                               for p in tuned if space[p]["type"] in NUMERIC},
            "explore_importance": {p: v for p, v in imp.items() if p != "_error"}}


def run_explore(config: str | Path | Protocol) -> dict:
    protocol, task, folds = context(config)
    noise = noise_floor(protocol)["explore"]
    ex = protocol["explore"]
    state_path = protocol.run_dir / "explore_state.json"
    st = read_json(state_path) or {"space": protocol["search_space"], "segment_start": 0, "rounds": [],
                                   "streak": 0, "done": False}
    if st["done"]:
        report = read_json(protocol.run_dir / "explore_report.json")
        if report is not None:
            log.info("explore already finished: %s", st["stop_reason"])
            return report
        # The rounds finished but the final report was not written (crash during it): write it now.
        study = optuna.load_study(study_name=protocol.study_name("explore", st["segment_start"]),
                                  storage=protocol.storage)
        return _finish(protocol, st, study, valid_trials(study.get_trials(deepcopy=False)), st["space"],
                       st["rounds"][-1])
    while True:
        r, seg, space = len(st["rounds"]), st["segment_start"], st["space"]
        name = protocol.study_name("explore", seg)
        study = optuna.create_study(study_name=name, storage=protocol.storage, direction=protocol["direction"],
                                    load_if_exists=True)
        study.sampler = _sampler(ex, seg, len(study.trials))
        objective = make_objective(task, folds, protocol["folds"]["n_folds"], space, {}, ex["trial_seeds"],
                                   ex["fidelity"], 0.0, protocol.maximize, prune=False)
        carried = sum("carried_from" in t.user_attrs for t in study.get_trials(deepcopy=False))
        n_failed = run_round(study, objective, carried + (r - seg + 1) * ex["trials_per_round"],
                             ex["trials_per_round"])
        trials = valid_trials(study.get_trials(deepcopy=False))
        if len(trials) < 2:
            raise RuntimeError(f"{name}: fewer than two valid trials (the rest failed); check the Task")
        ev = _evaluate_round(protocol, trials, space, st["rounds"][-1] if st["rounds"] else None, noise, name)
        ev.update(round=r, study=name, n_valid_trials=len(trials), last_trial=max(t.number for t in trials),
                  n_carried=carried, n_failed=n_failed, changes=[])
        st["streak"] = st["streak"] + 1 if ev["all_hold"] else 0
        log.info("explore round %d: %s", r, {k: v["holds"] for k, v in ev["rules"].items()})
        if st["streak"] >= 2:
            st.update(done=True, stop_reason="all stop rules held for two consecutive rounds")
        elif r + 1 >= ex["max_rounds"]:
            st.update(done=True, stop_reason=f"budget cap: {ex['max_rounds']} rounds, rules not all settled")
        else:
            new_space, changes = _changes(space, ev, ex)
            if changes:
                if all(new_space[p] == space[p] for p in space if space[p]["type"] in NUMERIC):
                    # Only choices were dropped: ranges are unchanged, so the trials with surviving choices
                    # stay in the pool (done before the state is saved; the copy is idempotent on a rerun).
                    n = _carry_over(protocol, trials, name, protocol.study_name("explore", r + 1), new_space)
                    changes.append(f"carry over {n} trials with surviving choices into the next study")
                ev["changes"] = changes
                st.update(space=new_space, segment_start=r + 1, streak=0)
        st["rounds"].append(ev)
        write_json(state_path, st)
        if st["done"]:
            return _finish(protocol, st, study, trials, space, ev)


def _finish(protocol: Protocol, st: dict, study: optuna.Study, trials: list, space: dict, ev: dict) -> dict:
    ex = protocol["explore"]
    stability = an.importance_stability(trials, protocol["direction"], ex["top_quantile"], ex["importance_seeds"],
                                        ex["bootstrap"], ex["seed"])
    proposal = _exit_proposal(protocol, trials, space, ev)
    fs_path = protocol.run_dir / "focus_space.yaml"
    header = ("# Proposed by explore. Review and edit before running focus.\n"
              "# Once focus has run, any edit needs a higher focus_version.\n")
    fs_path.write_text(header + yaml.safe_dump(proposal, sort_keys=False), encoding="utf-8")
    plots = an.save_plots(study, trials, protocol["direction"], protocol.run_dir / "analysis" / "explore",
                          ev["ranked"], ex["top_quantile"], intermediate=False)
    data = {"stop_reason": st["stop_reason"], "rounds": st["rounds"], "final_space": space,
            "importance_stability": stability, "proposal": proposal, "plots": plots,
            "interactions": an.INTERACTION_NOTE}
    imp = ev["importance"]
    tuned_items = proposal["tuned"].items()
    md = ["# Explore", "", f"**Stopped:** {st['stop_reason']}.", "",
          f"Rounds run: {len(st['rounds'])}; final study `{ev['study']}` with {ev['n_valid_trials']} valid trials.", ""]
    for rd in st["rounds"]:
        md += [f"## Round {rd['round']} ({rd['study']}, {rd['n_valid_trials']} trials, "
               f"{rd.get('n_failed', 0)} failed)", ""]
        md += rules_table(rd["rules"])
        md += [""] + ([f"- Change: {c}" for c in rd["changes"]] or ["- No change to the search space."]) + [""]
    md += ["## Parameters by importance", "",
           "| parameter | top-quantile importance | global importance (fANOVA) | spread (bootstrap std) | relevant |",
           "|---|---|---|---|---|"]
    for p in ev["ranked"]:
        spread = stability.get(p, {}).get("top_boot_std")
        md.append(f"| {p} | {fmt(imp['top'].get(p))} | {fmt(imp['global'].get(p))} | {fmt(spread)} | "
                  f"{'yes' if p in ev['relevant'] else 'no'} |")
    md += ["", f"Relevant = top-quantile importance >= {ex['relevance_min']}.", "",
           "## Proposed for Focus", "", f"Written to `{fs_path.name}`. Confirm or edit it, then run `focus`.", "",
           f"- Tuned: {fmt({p: s.get('choices', [s.get('low'), s.get('high')]) for p, s in tuned_items})}",
           f"- Fixed: {fmt(proposal['fixed'])}", f"- Variants (one Focus study each): {fmt(proposal['variants'])}",
           "", "## Interactions", "", an.INTERACTION_NOTE, "",
           f"Plots: `analysis/explore/` ({', '.join(plots)})."]
    write_report(protocol.run_dir, "explore", data, md)
    return data
