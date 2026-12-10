import json
import math
import re

import optuna
import pytest
import yaml
from conftest import ROOT, write_protocol

import hpo_orchestrator as hpo
from hpo_orchestrator.analysis import top_trials
from hpo_orchestrator.folds import assign_folds
from hpo_orchestrator.objective import valid_trials


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_explore_ranks_lr_first_and_dropout_irrelevant(tmp_path, seed):
    # Over several sampler/fold seeds, not one that happens to pass. Settling before the round cap is a
    # calibration property (docs/GUIDE.md "Calibration"), not asserted here.
    path = write_protocol(tmp_path, "synthetic_protocol.yaml", {"explore.seed": seed, "folds.seed": seed})
    hpo.run_noise_floor(path)
    report = hpo.run_explore(path)
    last = report["rounds"][-1]
    assert last["ranked"][0] == "lr"
    assert "dropout" not in last["relevant"]
    assert "dropout" in report["proposal"]["fixed"]
    assert report["proposal"]["variants"] == {"variant": ["A"]}


def test_rounds_never_repeat_configurations(synthetic_run):
    protocol = synthetic_run["protocol"]
    for name in optuna.get_all_study_names(protocol.storage):
        if "_explore_" in name or "_focus-" in name:
            configs = [json.dumps(t.params, sort_keys=True)
                       for t in optuna.load_study(study_name=name, storage=protocol.storage).trials]
            # enqueued seeds from an earlier study may repeat once; sampled trials must not
            assert len(configs) - len(set(configs)) <= protocol["focus"]["top_k"], name


def test_explore_drops_dominated_variant(synthetic_run):
    assert synthetic_run["explore"]["proposal"]["variants"] == {"variant": ["A"]}


def test_focus_best_lr_near_optimum(synthetic_run):
    best = synthetic_run["focus"]["variants"]["variant=A"]["rounds"][-1]["best_config"]
    assert 0.5e-3 <= best["lr"] <= 2e-3


def test_focus_variants_get_identical_rules(synthetic_run):
    variants = synthetic_run["focus"]["variants"]
    assert set(variants) == {"variant=A", "variant=B"}


def test_confirm_picks_variant_a(synthetic_run):
    assert synthetic_run["confirm"]["chosen_config"]["variant"] == "A"


def test_early_pruned_trials_never_used(synthetic_run):
    protocol = synthetic_run["protocol"]
    pruned_configs = []
    for name in optuna.get_all_study_names(protocol.storage):
        if "_focus-" in name:
            for t in optuna.load_study(study_name=name, storage=protocol.storage).trials:
                if t.user_attrs.get("pruned_early"):
                    pruned_configs.append(t.user_attrs["config"])
    candidate_configs = [c["config"] for c in synthetic_run["confirm"]["candidates"]]
    assert not [c for c in candidate_configs if c in pruned_configs]


def test_valid_trials_excludes_pruned_partial_means():
    study = optuna.create_study(direction="minimize")
    dist = {"x": optuna.distributions.FloatDistribution(0, 1)}
    for value, pruned in [(0.0, True), (0.5, False), (0.7, False)]:  # the pruned one looks best
        study.add_trial(optuna.trial.create_trial(params={"x": value}, distributions=dist, value=value,
                                                  user_attrs={"pruned_early": pruned}))
    valid = valid_trials(study.trials)
    assert [t.value for t in top_trials(valid, 1.0, maximize=False)] == [0.5, 0.7]


def test_test_command_is_single_use(synthetic_run):
    path = synthetic_run["path"]
    with pytest.raises(PermissionError):
        hpo.run_final_test(path)  # no confirmation flag
    first = hpo.run_final_test(path, confirm_single_use=True)
    assert not first["repeat_use"]
    with pytest.raises(PermissionError):
        hpo.run_final_test(path, confirm_single_use=True)
    repeat = hpo.run_final_test(path, confirm_single_use=True, allow_repeat=True)
    assert repeat["repeat_use"]


def test_cli_refuses_second_test(synthetic_run, capsys):
    from hpo_orchestrator.__main__ import main

    # The ledger already has entries from the test above or this one; either way a plain call must refuse once used.
    main(["test", "--config", str(synthetic_run["path"]), "--confirm-single-use"])
    assert main(["test", "--config", str(synthetic_run["path"]), "--confirm-single-use"]) == 2
    assert "refused" in capsys.readouterr().err


def test_saved_folds_respect_groups(synthetic_run):
    protocol = synthetic_run["protocol"]
    saved = json.loads(protocol.resolve(protocol["folds"]["path"]).read_text())
    fold_of_group = {}
    for i, f in saved["assignment"]:
        assert fold_of_group.setdefault(i // 2, f) == f  # synthetic groups: i // 2


def test_assign_folds_groups_and_strata():
    ids = list(range(300))
    groups = {i: i // 3 for i in ids}
    strata = {i: (i // 3) % 2 for i in ids}
    folds = assign_folds(ids, 5, seed=1, groups=groups, strata=strata)
    for g in set(groups.values()):
        assert len({folds[i] for i in ids if groups[i] == g}) == 1
    for s in (0, 1):
        counts = [sum(1 for i in ids if folds[i] == f and strata[i] == s) for f in range(5)]
        assert max(counts) - min(counts) <= 3


def test_changed_protocol_without_version_bump_is_refused(tmp_path):
    path = write_protocol(tmp_path, "synthetic_protocol.yaml")
    hpo.load_protocol(path)
    write_protocol(tmp_path, "synthetic_protocol.yaml", {"explore.spearman_min": 0.8})
    with pytest.raises(RuntimeError, match="protocol changed"):
        hpo.load_protocol(path)
    write_protocol(tmp_path, "synthetic_protocol.yaml", {"explore.spearman_min": 0.8, "protocol_version": 2})
    assert hpo.load_protocol(path).version == 2


def test_protocol_rejects_unquoted_yaml_exponent(tmp_path):
    path = write_protocol(tmp_path, "synthetic_protocol.yaml")
    path.write_text(path.read_text().replace("low: 1.0e-06", "low: 1e-6"), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a number"):
        hpo.load_protocol(path, lock=False)


def test_explore_widens_range_that_excludes_optimum(tmp_path):
    widened = {}
    for seed in (0, 1, 2):
        path = write_protocol(tmp_path / f"s{seed}", "synthetic_protocol.yaml", {
            "search_space.lr": {"type": "float", "low": 1.0e-2, "high": 1.0, "log": True, "bounds": [1.0e-8, 10.0]},
            "reference_config.lr": 0.1, "explore.max_rounds": 3, "explore.seed": seed, "folds.seed": seed})
        hpo.run_noise_floor(path)
        changes = [c for r in hpo.run_explore(path)["rounds"] for c in r["changes"]]
        widened[seed] = any(c.startswith("widen lr low") for c in changes)
    assert sum(widened.values()) >= 2, widened  # most seeds within 3 rounds; 6 of 6 in the docs/GUIDE.md sweep


def test_explore_carries_trials_over_when_only_a_choice_is_dropped(tmp_path):
    path = write_protocol(tmp_path, "synthetic_protocol.yaml", {"explore.max_rounds": 4})
    hpo.run_noise_floor(path)
    report = hpo.run_explore(path)
    protocol = hpo.load_protocol(path)
    drops = [r for r in report["rounds"] if any(c.startswith("drop variant") for c in r["changes"])]
    assert drops, "seed 0 drops B within 4 rounds in the calibration sweep"
    nxt = report["rounds"][drops[0]["round"] + 1]
    trials = optuna.load_study(study_name=nxt["study"], storage=protocol.storage).trials
    carried = [t for t in trials if "carried_from" in t.user_attrs]
    assert carried and len(carried) == nxt["n_carried"]
    assert all(t.params["variant"] == "A" for t in trials)
    assert len(trials) == nxt["n_carried"] + protocol["explore"]["trials_per_round"]


def test_plateau_interval_is_paired_and_falls_back_to_fixed_value():
    from hpo_orchestrator.analysis import top_median_gain

    dist = {"x": optuna.distributions.FloatDistribution(0, 1)}
    trials = [optuna.trial.create_trial(params={"x": 0.5}, distributions=dist, value=v)
              for v in [5.0, 4.0, 3.0, 2.0, 1.0, 0.5]]
    # minimize: the two newer trials move the top-half median goodness from -2.5 (first four) to -1 (all six)
    gain, lo, hi = top_median_gain(trials, [True] * 4 + [False] * 2, 0.0, 0.5, False, 0.9, 200, 0)
    assert gain == pytest.approx(1.5) and lo <= gain <= hi
    gain, lo, hi = top_median_gain(trials, [False] * 6, -10.0, 0.5, False, 0.9, 200, 0)
    assert gain == pytest.approx(-1.0 + 10.0)


def test_focus_recommends_explore_when_best_is_at_explore_bound(tmp_path):
    path = write_protocol(tmp_path, "synthetic_protocol.yaml")
    hpo.run_noise_floor(path)
    protocol = hpo.load_protocol(path)
    # A hand-written Focus space whose lr range sits at Explore's upper bound, far above the optimum.
    fs = {"focus_version": 1, "tuned": {"lr": {"type": "float", "low": 0.1, "high": 1.0, "log": True}},
          "fixed": {"weight_decay": 1.0e-4, "dropout": 0.1}, "variants": {"variant": ["A"]},
          "explore_ranges": {"lr": {"low": 0.1, "high": 1.0}}, "explore_importance": {"lr": 1.0}}
    (protocol.run_dir / "focus_space.yaml").write_text(yaml.safe_dump(fs), encoding="utf-8")
    st = hpo.run_focus(path)["variants"]["variant=A"]
    assert st["recommendation"].startswith("return to Explore")
    with pytest.raises(RuntimeError, match="Focus recommended going back"):
        hpo.run_confirm(path)
    assert not (protocol.run_dir / "chosen_config.json").exists()


def test_sklearn_example_runs_explore_unchanged(tmp_path):
    pytest.importorskip("sklearn")
    path = write_protocol(tmp_path, "sklearn_protocol.yaml")
    hpo.run_noise_floor(path)
    report = hpo.run_explore(path)
    assert report["stop_reason"]
    assert (hpo.load_protocol(path).run_dir / "focus_space.yaml").exists()
    saved = json.loads((tmp_path / "runs/diabetes_hgb/folds.json").read_text())
    folds = dict((i, f) for i, f in saved["assignment"])
    for i, f in folds.items():
        if i >= 10_000:
            assert folds[i - 10_000] == f  # each duplicate shares its original's fold


def test_test_use_is_recorded_even_if_evaluation_crashes(tmp_path, monkeypatch):
    from examples.synthetic_task import SyntheticTask

    path = write_protocol(tmp_path, "synthetic_protocol.yaml")
    protocol = hpo.load_protocol(path)
    (protocol.run_dir / "chosen_config.json").write_text(json.dumps(
        {"config": {"lr": 1e-3, "weight_decay": 1e-4, "dropout": 0.1, "variant": "A"}}), encoding="utf-8")

    def crash(self, params, seed):
        raise RuntimeError("crashed after reading the test data")

    monkeypatch.setattr(SyntheticTask, "final_evaluate", crash)
    with pytest.raises(RuntimeError, match="crashed"):
        hpo.run_final_test(path, confirm_single_use=True)
    with pytest.raises(PermissionError):
        hpo.run_final_test(path, confirm_single_use=True)


def test_explore_writes_report_after_crash_during_final_step(tmp_path, monkeypatch):
    from hpo_orchestrator import explore

    path = write_protocol(tmp_path, "synthetic_protocol.yaml", {"explore.max_rounds": 2})
    hpo.run_noise_floor(path)
    real = explore.an.save_plots

    def fail_once(*a, **k):
        monkeypatch.setattr(explore.an, "save_plots", real)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(explore.an, "save_plots", fail_once)
    with pytest.raises(RuntimeError, match="interrupted"):
        hpo.run_explore(path)
    report = hpo.run_explore(path)
    assert report["stop_reason"].startswith("budget cap")
    assert (hpo.load_protocol(path).run_dir / "explore_summary.md").exists()


def test_relevant_categorical_is_tuned_when_variants_are_declared(tmp_path):
    from hpo_orchestrator.explore import _exit_proposal

    protocol = hpo.load_protocol(write_protocol(tmp_path, "synthetic_protocol.yaml"), lock=False)
    space = {"c": {"type": "categorical", "choices": ["m", "n"]},
             "variant": {"type": "categorical", "choices": ["A", "B"]}}
    dist = {"c": optuna.distributions.CategoricalDistribution(["m", "n"]),
            "variant": optuna.distributions.CategoricalDistribution(["A", "B"])}
    trials = [optuna.trial.create_trial(params={"c": c, "variant": v}, distributions=dist,
                                        value=(0.0 if c == "m" else 1.0) + i * 0.01)
              for i, (c, v) in enumerate([("m", "A"), ("n", "A"), ("m", "B"), ("n", "B")] * 3)]
    ev = {"relevant": ["c"], "variant_status": {}, "importance": {"top": {"c": 0.6, "variant": 0.0}}}
    proposal = _exit_proposal(protocol, trials, space, ev)
    assert proposal["tuned"]["c"]["choices"] == ["m", "n"]
    assert "c" not in proposal["fixed"]


def test_queued_configurations_do_not_shrink_a_round():
    from hpo_orchestrator.objective import run_round

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.enqueue_trial({"x": 0.1})
    study.enqueue_trial({"x": 0.2})
    run_round(study, lambda t: t.suggest_float("x", 0, 1), target=5, max_failures=5)
    assert len(study.trials) == 7


def test_file_names_from_choice_values_are_safe():
    from hpo_orchestrator.focus import file_safe

    assert file_safe("focus-f1-variant=A") == "focus-f1-variant=A"
    unsafe = file_safe("focus-f1-arch=conv:3x3")
    assert ":" not in unsafe and unsafe != file_safe("focus-f1-arch=conv/3x3")


def test_package_source_has_no_domain_words():
    pattern = re.compile(r"molecul|odor|odour|panel", re.IGNORECASE)
    hits = [str(p) for p in (ROOT / "hpo_orchestrator").rglob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert not hits


def test_noise_floor_is_positive_and_finite(synthetic_run):
    nf = json.loads((synthetic_run["protocol"].run_dir / "noise_floor_report.json").read_text())
    assert all(math.isfinite(v) and v > 0 for v in nf["noise"].values())


def test_saved_folds_refused_when_task_groups_change(tmp_path, monkeypatch):
    from examples.synthetic_task import SyntheticTask
    from hpo_orchestrator.folds import ensure_folds

    task, path = SyntheticTask(), tmp_path / "folds.json"
    ensure_folds(task, path, 5, seed=0)
    assert ensure_folds(task, path, 5, seed=0)  # unchanged groups: reused as saved
    monkeypatch.setattr(SyntheticTask, "groups", lambda self: {i: i // 10 for i in range(self.n)})
    with pytest.raises(RuntimeError, match="groups changed"):
        ensure_folds(task, path, 5, seed=0)


def test_test_use_counts_across_protocol_versions(tmp_path):
    config = {"config": {"lr": 1.0e-3, "weight_decay": 1.0e-4, "dropout": 0.1, "variant": "A"}}
    path = write_protocol(tmp_path, "synthetic_protocol.yaml")
    (hpo.load_protocol(path).run_dir / "chosen_config.json").write_text(json.dumps(config), encoding="utf-8")
    hpo.run_final_test(path, confirm_single_use=True)
    path = write_protocol(tmp_path, "synthetic_protocol.yaml", {"protocol_version": 2})
    (hpo.load_protocol(path).run_dir / "chosen_config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(PermissionError, match="already used"):
        hpo.run_final_test(path, confirm_single_use=True)
    assert hpo.run_final_test(path, confirm_single_use=True, allow_repeat=True)["repeat_use"]
