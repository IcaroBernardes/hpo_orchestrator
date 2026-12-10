"""Stage 3a, Confirm (paired re-run on fresh seeds) and stage 3b, the single-use test evaluation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna

from . import analysis as an
from .common import context, log
from .focus import load_focus_space
from .objective import evaluate_config, valid_trials
from .protocol import Protocol
from .report import fmt, read_json, write_json, write_report
from .task import split_score


def candidates(protocol: Protocol, top_k: int, fv: int) -> list[dict]:
    """Top K distinct configurations across all Focus studies of focus version ``fv``, best first."""
    prefix, suffix = f"{protocol.project}_focus-f{fv}-", f"_p{protocol.version}"
    names = [n for n in optuna.get_all_study_names(protocol.storage) if n.startswith(prefix) and n.endswith(suffix)]
    if not names:
        raise RuntimeError("no Focus studies found for this focus version: run focus first")
    trials = [t for n in names for t in valid_trials(
        optuna.load_study(study_name=n, storage=protocol.storage).get_trials(deepcopy=False))]
    out, seen = [], set()
    for t in an.top_trials(trials, 1.0, protocol.maximize):
        key = json.dumps(t.user_attrs["config"], sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            out.append({"config": t.user_attrs["config"], "focus_value": t.value, "trial": t.number})
        if len(out) == top_k:
            break
    return out


def _stats(protocol: Protocol, scores: dict, n: int, seeds: list[int], n_folds: int) -> dict:
    g = protocol.goodness
    pairs = [(s, f) for s in seeds for f in range(n_folds)]
    mat = np.array([[scores[f"{i}|{s}|{f}"] for s, f in pairs] for i in range(n)])
    seed_means = np.array([[np.mean([scores[f"{i}|{s}|{f}"] for f in range(n_folds)]) for s in seeds]
                           for i in range(n)])
    order = sorted(range(n), key=lambda i: -g(mat[i].mean()))
    gm = np.vectorize(g)(mat)
    wins = [[int((gm[i] > gm[j]).sum()) if i != j else 0 for j in range(n)] for i in range(n)]
    return {"order": order, "mean": mat.mean(axis=1).tolist(), "std": mat.std(axis=1).tolist(),
            "seed_mean_std": seed_means.std(axis=1, ddof=1).tolist() if len(seeds) > 1 else [0.0] * n,
            "wins": wins, "seed_means": seed_means.tolist(), "n_pairs": len(pairs)}


def _simpler(a: dict, b: dict, order: list[dict]) -> int | None:
    """0 if config a is simpler, 1 if b is, None if the simplicity order can't separate them."""
    for r in order:
        p = r["param"]
        if p not in a or p not in b or a[p] == b[p]:
            continue
        if "order" in r:
            ia = r["order"].index(a[p]) if a[p] in r["order"] else len(r["order"])
            ib = r["order"].index(b[p]) if b[p] in r["order"] else len(r["order"])
            if ia != ib:
                return 0 if ia < ib else 1
        else:
            lower_simpler = r["simpler"] == "lower"
            return 0 if (a[p] < b[p]) == lower_simpler else 1
    return None


def run_confirm(config: str | Path | Protocol) -> dict:
    protocol, task, folds = context(config)
    co, n_folds = protocol["confirm"], protocol["folds"]["n_folds"]
    fv = load_focus_space(protocol)["focus_version"]
    focus_report = read_json(protocol.run_dir / f"focus_f{fv}_report.json")
    if focus_report is None:
        raise RuntimeError(f"no Focus report for focus version {fv}: run focus first and let it finish")
    sent_back = {lab: st["recommendation"] for lab, st in focus_report["variants"].items() if st.get("recommendation")}
    if sent_back:
        raise RuntimeError(f"Focus recommended going back for {sent_back}; Confirm would only confirm a configuration "
                           "from a region Focus judged incomplete. Follow the recommendation, then run Focus again "
                           "under a higher focus_version.")
    state_path = protocol.run_dir / f"confirm_f{fv}_state.json"
    # Candidates are frozen at the first confirm run of this focus version, so re-running Focus under the same
    # version can't change what is being confirmed; a new focus version gets its own Confirm.
    st = read_json(state_path) or {"focus_version": fv, "candidates": candidates(protocol, co["top_k"], fv),
                                   "scores": {}, "extra_seeds_used": False}
    n = len(st["candidates"])

    def score_all(seeds: list[int]) -> None:
        for i, cand in enumerate(st["candidates"]):
            for s in seeds:
                if all(f"{i}|{s}|{f}" in st["scores"] for f in range(n_folds)):
                    continue
                got = evaluate_config(task, cand["config"], folds, n_folds, [s], {})
                st["scores"].update({f"{i}|{s}|{f}": v for (_, f), v in got.items()})
                write_json(state_path, st)  # per (config, seed): a crash keeps finished work

    seeds = list(co["seeds"])
    score_all(seeds)
    write_json(state_path, st)
    decision, recommendation, chosen = [], None, None
    stats = _stats(protocol, st["scores"], n, seeds, n_folds)

    def tie_check(stats: dict) -> tuple[bool, float, float]:
        a, b = stats["order"][:2]
        pooled = float(np.sqrt((stats["seed_mean_std"][a] ** 2 + stats["seed_mean_std"][b] ** 2) / 2))
        gap = abs(stats["mean"][a] - stats["mean"][b])
        return gap < co["tie_threshold"] * pooled, gap, pooled

    if n == 1:
        chosen = 0
        decision.append("only one distinct candidate: chosen without comparison")
    else:
        tied, gap, pooled = tie_check(stats)
        decision.append(f"top two differ by {gap:.4g}; tie threshold {co['tie_threshold']} x pooled std {pooled:.4g} "
                        f"= {co['tie_threshold'] * pooled:.4g} -> {'tie' if tied else 'not a tie'}")
        if tied:
            if not st["extra_seeds_used"]:
                st["extra_seeds_used"] = True
                write_json(state_path, st)
            seeds = seeds + list(co["extra_seeds"])
            score_all(seeds)
            stats = _stats(protocol, st["scores"], n, seeds, n_folds)
            tied, gap, pooled = tie_check(stats)
            decision.append(f"rule 1: added seeds {co['extra_seeds']} once; now differ by {gap:.4g} vs "
                            f"{co['tie_threshold'] * pooled:.4g} -> {'still tied' if tied else 'resolved'}")
        a, b = stats["order"][:2]
        if tied:
            pick = _simpler(st["candidates"][a]["config"], st["candidates"][b]["config"], co["simplicity_order"])
            chosen = [a, b][pick] if pick is not None else a
            decision.append("rule 2: still tied, chose by simplicity order" if pick is not None else
                            "rule 2: still tied and the simplicity order can't separate them; kept the higher mean")
        else:
            leaders = []
            for drop in seeds:  # leave-one-seed-out subsets
                sub = [s for s in seeds if s != drop]
                leaders.append(_stats(protocol, st["scores"], n, sub, n_folds)["order"][0])
            if len(set(leaders)) > 1:
                recommendation = "return to Focus: the leader changes between seed subsets"
                decision.append(f"rule 3: leader per leave-one-seed-out subset {leaders} is unstable; nothing chosen")
            else:
                chosen = a
                decision.append(f"leader stable across all leave-one-seed-out subsets (candidate {a})")
    data = {"focus_version": fv, "candidates": st["candidates"], "seeds": seeds, "stats": stats, "decision": decision,
            "recommendation": recommendation, "chosen": chosen,
            "chosen_config": st["candidates"][chosen]["config"] if chosen is not None else None}
    if chosen is not None:
        write_json(protocol.run_dir / "chosen_config.json",
                   {"config": st["candidates"][chosen]["config"], "protocol_version": protocol.version,
                    "focus_version": fv})
    md = ["# Confirm", "", f"Focus space version {fv}.", "",
          f"{n} distinct candidates from Focus (early-pruned trials excluded), re-run on seeds "
          f"{seeds} (none used in Focus) x {n_folds} saved folds = {stats['n_pairs']} paired runs each.", "",
          "| rank | candidate | mean | std | wins vs others (pairs) | config |", "|---|---|---|---|---|---|"]
    for rank, i in enumerate(stats["order"], 1):
        md.append(f"| {rank} | {i} | {fmt(stats['mean'][i])} | {fmt(stats['std'][i])} | "
                  f"{fmt([stats['wins'][i][j] for j in range(n) if j != i])} | {fmt(st['candidates'][i]['config'])} |")
    md += ["", "## Decision", ""] + [f"- {d}" for d in decision] + [""]
    md.append(f"**Chosen:** candidate {chosen}: {fmt(data['chosen_config'])}. Written to `chosen_config.json`."
              if chosen is not None else f"**Recommendation:** {recommendation}.")
    write_report(protocol.run_dir, f"confirm_f{fv}", data, md)
    log.info("confirm: %s", decision[-1])
    return data


def run_final_test(config: str | Path | Protocol, confirm_single_use: bool = False, allow_repeat: bool = False) -> dict:
    """Evaluate the chosen configuration on the test data, once per protocol version."""
    if not confirm_single_use:
        raise PermissionError("the test evaluation is single-use: pass --confirm-single-use (confirm_single_use=True)")
    protocol, task, _ = context(config, need_folds=False)
    chosen = read_json(protocol.run_dir / "chosen_config.json")
    if chosen is None:
        raise RuntimeError("no chosen_config.json: run confirm first (and it must choose a configuration)")
    ledger = protocol.resolve(protocol["test"]["ledger"])
    entries = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines() if line.strip()] \
        if ledger.exists() else []
    # Any earlier use counts, under any protocol version: bumping the version must not reset the test set.
    prior = [e for e in entries if e["project"] == protocol.project and e.get("status", "started") == "started"]
    if prior and not allow_repeat:
        versions = sorted({e["protocol_version"] for e in prior})
        raise PermissionError(f"the test set of project {protocol.project!r} was already used ({len(prior)} time(s), "
                              f"protocol version(s) {versions}, first on {prior[0]['date']}). Pass --allow-repeat to "
                              "evaluate again; the ledger will record it as a repeat use.")

    def append(record: dict) -> None:
        ledger.parent.mkdir(parents=True, exist_ok=True)
        with ledger.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    base = {"project": protocol.project, "protocol_version": protocol.version, "protocol_hash": protocol.hash,
            "config": chosen["config"], "repeat_use": bool(prior)}
    # Recorded before the test data is touched: a crash during the evaluation still counts as a use.
    append({"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "started", **base})
    score, extras = split_score(task.final_evaluate(dict(chosen["config"]), protocol["test"]["seed"]))
    record = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "status": "completed", **base,
              "score": score, "metrics": extras}
    append(record)
    log.info("test score %s (recorded in %s)", score, ledger)
    return record
