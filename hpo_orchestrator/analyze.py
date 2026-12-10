"""The analysis step as its own command: importances, their spread and plots for one study."""

from __future__ import annotations

from pathlib import Path

import optuna

from . import analysis as an
from .common import context
from .objective import valid_trials
from .protocol import Protocol
from .report import fmt, read_json, write_report


def run_analysis(config: str | Path | Protocol, study: str | None = None) -> dict:
    """Analyse ``study`` (default: the current Explore study)."""
    protocol, _, _ = context(config, need_folds=False)
    if study is None:
        st = read_json(protocol.run_dir / "explore_state.json")
        if st is None:
            raise RuntimeError("no explore study yet; pass --study NAME")
        study = protocol.study_name("explore", st["segment_start"])
    s = optuna.load_study(study_name=study, storage=protocol.storage)
    trials = valid_trials(s.get_trials(deepcopy=False))
    ex = protocol["explore"]
    imps = an.importances(trials, protocol["direction"], ex["top_quantile"], ex["seed"])
    stability = an.importance_stability(trials, protocol["direction"], ex["top_quantile"], ex["importance_seeds"],
                                        ex["bootstrap"], ex["seed"])
    order = an.ranked(imps["top"])
    out_dir = protocol.run_dir / "analysis" / study
    plots = an.save_plots(s, trials, protocol["direction"], out_dir, order, ex["top_quantile"])
    data = {"study": study, "n_valid_trials": len(trials), "importance": imps, "stability": stability, "plots": plots}
    md = [f"# Analysis of `{study}`", "", f"{len(trials)} valid trials (early-pruned excluded).", "",
          "| parameter | top-quantile | global (fANOVA) | fANOVA seed std | bootstrap std (top / global) |",
          "|---|---|---|---|---|"]
    for p in order:
        sp = stability.get(p, {})
        md.append(f"| {p} | {fmt(imps['top'].get(p))} | {fmt(imps['global'].get(p))} | "
                  f"{fmt(sp.get('global_seed_std'))} | "
                  f"{fmt(sp.get('top_boot_std'))} / {fmt(sp.get('global_boot_std'))} |")
    md += ["", an.INTERACTION_NOTE, "", f"Plots in `{out_dir.name}/`: {', '.join(plots)}."]
    write_report(out_dir, "analysis", data, md)
    return data
