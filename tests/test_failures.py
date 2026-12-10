"""What a user of the library can get wrong, and what the orchestrator must do about it. Small, fast runs."""

import json
import math

import optuna
import pytest
import yaml
from conftest import write_protocol

import hpo_orchestrator as hpo
from examples.synthetic_task import SyntheticTask
from hpo_orchestrator.folds import assign_folds, ensure_folds
from hpo_orchestrator.task import Task, load_task

TINY = {"folds.n_folds": 3, "noise_floor.seeds": [0, 1],
        "explore.trials_per_round": 10, "explore.max_rounds": 2, "explore.importance_seeds": 1,
        "explore.bootstrap": 2, "explore.variant_bootstrap": 50, "explore.plateau_bootstrap": 50,
        "focus.trials_per_round": 6, "focus.max_rounds": 2,
        "confirm.seeds": [100, 101, 102], "confirm.extra_seeds": [103]}

FOCUS_SPACE = {"focus_version": 1, "tuned": {"lr": {"type": "float", "low": 1.0e-4, "high": 1.0e-2, "log": True}},
               "fixed": {"weight_decay": 1.0e-4, "dropout": 0.1}, "variants": {"variant": ["A"]},
               "explore_ranges": {"lr": {"low": 1.0e-6, "high": 1.0}}, "explore_importance": {"lr": 1.0}}


class MaxTask(SyntheticTask):
    """The synthetic Task as a score to maximize: same optimum, opposite sign."""

    def evaluate(self, *args, **kwargs):
        return -super().evaluate(*args, **kwargs)

    def final_evaluate(self, *args, **kwargs):
        return -super().final_evaluate(*args, **kwargs)


class NotATask:
    pass


def tiny(tmp_path, edits=None, drop=(), replace=None):
    """Tiny synthetic protocol; ``drop`` removes dotted keys, ``replace`` edits the YAML text."""
    path = write_protocol(tmp_path, "synthetic_protocol.yaml", {**TINY, **(edits or {})})
    if drop:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for dotted in drop:
            *parents, last = dotted.split(".")
            node = data
            for k in parents:
                node = node[k]
            del node[last]
        path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    for old, new in (replace or {}).items():
        text = path.read_text(encoding="utf-8")
        assert old in text, old
        path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def write_focus_space(protocol, fs=FOCUS_SPACE):
    (protocol.run_dir / "focus_space.yaml").write_text(yaml.safe_dump(fs, sort_keys=False), encoding="utf-8")


# ---------------------------------------------------------------- protocol validation

@pytest.mark.parametrize("edits, drop, replace, match", [
    ({}, ["explore.max_rounds"], None, r"protocol explore: missing keys \['max_rounds'\]"),
    ({}, ["direction"], None, r"top level: missing keys \['direction'\]"),
    ({"explore.max_round": 3}, [], None, r"unknown keys \['max_round'\]"),
    ({"folds.n_folds": "5"}, [], None, r"folds.n_folds: wrong type str"),
    ({"folds.n_folds": 5.0}, [], None, r"folds.n_folds: wrong type float"),
    ({"explore.top_quantile": True}, [], None, r"explore.top_quantile: wrong type bool"),
    ({"focus.use_pruner": 1}, [], None, r"focus.use_pruner: wrong type int"),
    ({}, [], {"tie_threshold: 1.0": "tie_threshold: 1e-3"}, r"confirm.tie_threshold: wrong type str"),
    ({}, [], {"lr: 0.01": "lr: 1e-2"}, r"reference_config: lr must be a number"),
    ({"direction": "max"}, [], None, r"direction must be 'minimize' or 'maximize'"),
    ({"explore.sampler": "tpe"}, [], None, r"explore.sampler must be 'random' or 'qmc'"),
    ({"focus.sampler": "random"}, [], None, r"focus.sampler must be 'tpe' or 'auto'"),
    ({"confirm.seeds": [0, 100]}, [], None, r"confirm seeds must not be used in focus: \[0\]"),
    ({"confirm.extra_seeds": [0]}, [], None, r"confirm seeds must not be used in focus: \[0\]"),
    ({"confirm.simplicity_order": [{"param": "momentum", "simpler": "lower"}]}, [], None,
     r"unknown parameter 'momentum'"),
    ({"confirm.simplicity_order": [{"param": "dropout"}]}, [], None, r"give simpler: lower\|higher"),
    ({"confirm.simplicity_order": ["variant"]}, [], None, r"simplicity_order"),
    ({"search_space.dropout.when": {"variant": "A"}}, [], None,
     r"dropout: 'when' parent 'variant' must be declared before it"),
    ({"explore.variant_params": ["lr"]}, [], None, r"lr is not a categorical parameter"),
    ({}, ["reference_config.dropout"], None, r"reference_config: missing value for dropout"),
    ({"reference_config.momentum": 0.9}, [], None, r"reference_config: unknown parameters \['momentum'\]"),
    ({"search_space.lr.low": 0.0}, [], None, r"lr: log scale needs low > 0"),
    ({"search_space.dropout.low": 0.5}, [], None, r"dropout: low must be below high"),
    ({"search_space.lr.lgo": True}, [], None, r"lr: unknown keys \['lgo'\]"),
    ({"search_space.lr": 0.01}, [], None, r"lr: type must be float, int or categorical"),
    ({"search_space.dropout.bounds": [0.1, 0.9]}, [], None, r"dropout: bounds must contain"),
    ({"search_space.variant.choices": []}, [], None, r"variant: categorical needs a non-empty choices list"),
])
def test_protocol_validation_refuses(tmp_path, edits, drop, replace, match):
    path = tiny(tmp_path, edits, drop, replace)
    with pytest.raises(ValueError, match=match):
        hpo.load_protocol(path, lock=False)


def test_empty_protocol_file_is_refused(tmp_path):
    path = tmp_path / "protocol.yaml"
    path.write_text("# nothing yet\n", encoding="utf-8")
    with pytest.raises(ValueError, match="protocol must be a mapping"):
        hpo.load_protocol(path)


def test_cli_returns_2_on_invalid_protocol(tmp_path, capsys):
    from hpo_orchestrator.__main__ import main

    path = tiny(tmp_path, {"explore.sampler": "tpe"})
    assert main(["noise-floor", "--config", str(path)]) == 2
    assert "refused: explore.sampler" in capsys.readouterr().err


def test_noise_floor_needs_two_seeds(tmp_path):
    with pytest.raises(ValueError, match="at least two seeds"):
        hpo.run_noise_floor(tiny(tmp_path, {"noise_floor.seeds": [0]}))


# ---------------------------------------------------------------- task loading and return values

@pytest.mark.parametrize("spec, exc, match", [
    ("examples.synthetic_task.SyntheticTask", ValueError, r"module.path:ClassName"),
    ("no_such_module_xyz:Task", ValueError, r"module not found.*no_such_module_xyz"),
    ("examples.synthetic_task:NoSuchTask", ValueError, r"has no class 'NoSuchTask'"),
    ("test_failures:NotATask", TypeError, r"must subclass hpo_orchestrator.Task"),
])
def test_load_task_refuses(spec, exc, match):
    with pytest.raises(exc, match=match):
        load_task(spec)


def test_task_kwargs_reach_the_task():
    assert load_task("examples.synthetic_task:SyntheticTask", {"n_samples": 30}).n == 30


def test_evaluate_dict_without_score_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(SyntheticTask, "evaluate", lambda self, *a: {"loss": 1.0})
    with pytest.raises(ValueError, match="'score' key"):
        hpo.run_noise_floor(tiny(tmp_path))


def test_evaluate_dict_extras_are_kept_on_trials(tmp_path, monkeypatch):
    path = tiny(tmp_path, {"explore.max_rounds": 1})
    hpo.run_noise_floor(path)
    real = SyntheticTask.evaluate
    monkeypatch.setattr(SyntheticTask, "evaluate", lambda self, *a: {"score": real(self, *a), "acc": 0.5})
    hpo.run_explore(path)
    protocol = hpo.load_protocol(path)
    t = optuna.load_study(study_name=protocol.study_name("explore", 0), storage=protocol.storage).trials[0]
    assert all(m == {"acc": 0.5} for m in t.user_attrs["instance_metrics"].values())


# ---------------------------------------------------------------- stage order

def _setup_none(path):
    pass


def _setup_noise(path):
    hpo.run_noise_floor(path)


def _setup_noise_and_space(path):
    hpo.run_noise_floor(path)
    write_focus_space(hpo.load_protocol(path))


@pytest.mark.parametrize("command, run, setup, match", [
    ("explore", lambda p: hpo.run_explore(p), _setup_none, "run the noise-floor command first"),
    ("focus", lambda p: hpo.run_focus(p), _setup_none, "run the noise-floor command first"),
    ("focus", lambda p: hpo.run_focus(p), _setup_noise, "run explore first"),
    ("confirm", lambda p: hpo.run_confirm(p), _setup_noise, "run explore first"),
    ("confirm", lambda p: hpo.run_confirm(p), _setup_noise_and_space, "run focus first"),
    ("test", lambda p: hpo.run_final_test(p, confirm_single_use=True), _setup_noise_and_space, "run confirm first"),
])
def test_stages_refuse_to_run_out_of_order(tmp_path, capsys, command, run, setup, match):
    from hpo_orchestrator.__main__ import main

    path = tiny(tmp_path)
    setup(path)
    with pytest.raises(RuntimeError, match=match):
        run(path)
    argv = [command, "--config", str(path)] + (["--confirm-single-use"] if command == "test" else [])
    assert main(argv) == 2
    assert match in capsys.readouterr().err


# ---------------------------------------------------------------- folds

def test_fewer_groups_than_folds_is_refused():
    with pytest.raises(ValueError, match="4 groups cannot fill 5 folds"):
        assign_folds(list(range(4)), 5, seed=0)
    with pytest.raises(ValueError, match="3 groups cannot fill 5 folds"):
        assign_folds(list(range(30)), 5, seed=0, groups={i: i % 3 for i in range(30)})


def test_saved_folds_refused_when_ids_change(tmp_path, monkeypatch):
    task, path = SyntheticTask(n_samples=40), tmp_path / "folds.json"
    ensure_folds(task, path, 5, seed=0)
    monkeypatch.setattr(SyntheticTask, "development_ids", lambda self: list(range(self.n - 2)))
    with pytest.raises(RuntimeError, match="different set of development IDs"):
        ensure_folds(task, path, 5, seed=0)


def test_saved_folds_refused_when_n_folds_changes(tmp_path):
    task, path = SyntheticTask(n_samples=40), tmp_path / "folds.json"
    ensure_folds(task, path, 5, seed=0)
    with pytest.raises(RuntimeError, match="has 5 folds, the protocol asks for 3"):
        ensure_folds(task, path, 3, seed=0)


def test_saved_folds_refused_when_seed_changes(tmp_path):
    task, path = SyntheticTask(n_samples=40), tmp_path / "folds.json"
    ensure_folds(task, path, 5, seed=0)
    with pytest.raises(RuntimeError, match="split with folds.seed 0, the protocol now says 1"):
        ensure_folds(task, path, 5, seed=1)


def test_fold_file_without_a_seed_is_still_accepted(tmp_path):
    task, path = SyntheticTask(n_samples=40), tmp_path / "folds.json"
    first = ensure_folds(task, path, 5, seed=0)
    saved = json.loads(path.read_text(encoding="utf-8"))
    del saved["seed"]
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert ensure_folds(task, path, 5, seed=1) == first


def test_duplicate_ids_refused_with_and_without_saved_folds(tmp_path, monkeypatch):
    task, path = SyntheticTask(n_samples=40), tmp_path / "folds.json"
    real = SyntheticTask.development_ids
    monkeypatch.setattr(SyntheticTask, "development_ids", lambda self: real(self) + [0])
    with pytest.raises(ValueError, match="must be unique"):
        ensure_folds(task, path, 5, seed=0)
    monkeypatch.setattr(SyntheticTask, "development_ids", real)
    ensure_folds(task, path, 5, seed=0)
    monkeypatch.setattr(SyntheticTask, "development_ids", lambda self: real(self) + [0])
    with pytest.raises(ValueError, match="must be unique"):
        ensure_folds(task, path, 5, seed=0)


def test_string_ids_round_trip_through_the_fold_file(tmp_path, monkeypatch):
    task, path = SyntheticTask(n_samples=40), tmp_path / "folds.json"
    monkeypatch.setattr(SyntheticTask, "development_ids", lambda self: [f"s{i}" for i in range(self.n)])
    monkeypatch.setattr(SyntheticTask, "groups", lambda self: {f"s{i}": i // 2 for i in range(self.n)})
    monkeypatch.setattr(SyntheticTask, "strata", lambda self: None)
    first = ensure_folds(task, path, 5, seed=0)
    assert ensure_folds(task, path, 5, seed=0) == first


# ---------------------------------------------------------------- NaN / inf scores

def _bad_where(lr_high, lr_low):
    real = SyntheticTask.evaluate

    def evaluate(self, params, *a):
        if params["lr"] > lr_high:
            return float("nan")
        if params["lr"] < lr_low:
            return float("inf") if params["variant"] == "A" else float("-inf")
        return real(self, params, *a)
    return evaluate


def test_nan_and_inf_trials_fail_and_never_rank(tmp_path, monkeypatch):
    path = tiny(tmp_path, {"explore.max_rounds": 1})
    hpo.run_noise_floor(path)
    monkeypatch.setattr(SyntheticTask, "evaluate", _bad_where(0.05, 1.0e-5))
    report = hpo.run_explore(path)
    protocol = hpo.load_protocol(path)
    trials = optuna.load_study(study_name=protocol.study_name("explore", 0), storage=protocol.storage).trials
    done = [t for t in trials if t.state == optuna.trial.TrialState.COMPLETE]
    failed = [t for t in trials if t.state == optuna.trial.TrialState.FAIL]
    assert failed, "seed 0 draws lr outside [1e-5, 0.05] in round 0"
    assert all(t.params["lr"] > 0.05 or t.params["lr"] < 1.0e-5 for t in failed)
    assert all(math.isfinite(t.value) for t in done)
    assert report["rounds"][-1]["n_valid_trials"] == len(done)
    # failures were replaced: the round still holds its full size, and the report counts them
    assert len(done) == protocol["explore"]["trials_per_round"]
    assert report["rounds"][-1]["n_failed"] == len(failed)
    summary = (protocol.run_dir / "explore_summary.md").read_text(encoding="utf-8")
    assert f"{len(failed)} failed" in summary


def test_focus_round_replaces_failed_trials_and_reports_them(tmp_path, monkeypatch):
    path = tiny(tmp_path, {"focus.max_rounds": 1, "focus.use_pruner": False})
    _setup_noise(path)
    protocol = hpo.load_protocol(path)
    write_focus_space(protocol, {**FOCUS_SPACE, "tuned": {"lr": {"type": "float", "low": 1.0e-4, "high": 1.0,
                                                                  "log": True}}})
    monkeypatch.setattr(SyntheticTask, "evaluate", _bad_where(0.05, 0.0))
    rd = hpo.run_focus(path)["variants"]["variant=A"]["rounds"][-1]
    assert rd["n_failed"] > 0, "about a quarter of the log range lies above 0.05"
    assert rd["n_valid"] == protocol["focus"]["trials_per_round"]


def test_a_changed_fold_seed_is_refused_after_a_version_bump(tmp_path, capsys):
    from hpo_orchestrator.__main__ import main

    path = tiny(tmp_path)
    hpo.run_noise_floor(path)
    fold_file = hpo.load_protocol(path).resolve(hpo.load_protocol(path)["folds"]["path"])
    before = fold_file.read_bytes()
    bumped = tiny(tmp_path, {"protocol_version": 2, "folds.seed": 7})
    assert main(["noise-floor", "--config", str(bumped)]) == 2
    assert "folds.seed" in capsys.readouterr().err
    assert fold_file.read_bytes() == before  # refused, never re-split


def test_failed_trials_do_not_shrink_a_round():
    from hpo_orchestrator.objective import run_round

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))

    def objective(trial):
        x = trial.suggest_float("x", 0, 1)
        return float("nan") if x > 0.5 else x

    n_failed = run_round(study, objective, target=10, max_failures=100)  # about half fail: cap far away
    assert sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) == 10
    assert n_failed == sum(t.state == optuna.trial.TrialState.FAIL for t in study.trials) > 0


def test_a_task_that_always_fails_stops_at_the_failure_cap():
    from hpo_orchestrator.objective import run_round

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    n_failed = run_round(study, lambda t: t.suggest_float("x", 0, 1) * float("nan"), target=4, max_failures=4)
    assert n_failed == len(study.trials) == 4


def test_a_failing_queued_configuration_is_not_retried():
    from hpo_orchestrator.objective import run_round

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    study.enqueue_trial({"x": 2.9})
    n_failed = run_round(study, lambda t: float("nan") if t.suggest_float("x", 0, 3) > 2.5 else 0.0,
                         target=3, max_failures=10)
    fixed = [t for t in study.trials if "fixed_params" in t.system_attrs]
    assert len(fixed) == 1 and fixed[0].state == optuna.trial.TrialState.FAIL
    assert sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) == 3
    assert n_failed >= 1


def test_a_full_round_runs_nothing_and_a_crashed_trial_is_not_counted():
    from hpo_orchestrator.objective import run_round

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    run_round(study, lambda t: t.suggest_float("x", 0, 1), target=3, max_failures=3)
    study.ask()  # left RUNNING, as a crash would leave it
    assert run_round(study, lambda t: t.suggest_float("x", 0, 1), target=3, max_failures=3) == 0
    assert len(study.trials) == 4
    assert study.trials[-1].state == optuna.trial.TrialState.FAIL


def test_focus_never_picks_a_nan_or_inf_trial(tmp_path, monkeypatch):
    path = tiny(tmp_path, {"focus.max_rounds": 1, "focus.trials_per_round": 10})
    _setup_noise(path)
    protocol = hpo.load_protocol(path)
    write_focus_space(protocol, {**FOCUS_SPACE, "tuned": {"lr": {"type": "float", "low": 1.0e-6, "high": 1.0,
                                                                  "log": True}}})
    monkeypatch.setattr(SyntheticTask, "evaluate", _bad_where(0.05, 1.0e-5))
    best = hpo.run_focus(path)["variants"]["variant=A"]["rounds"][-1]["best_config"]
    assert 1.0e-5 <= best["lr"] <= 0.05


def test_every_trial_failing_gives_a_clear_error(tmp_path, monkeypatch):
    path = tiny(tmp_path)
    hpo.run_noise_floor(path)
    monkeypatch.setattr(SyntheticTask, "evaluate", lambda self, *a: float("nan"))
    with pytest.raises(RuntimeError, match="fewer than two valid trials"):
        hpo.run_explore(path)


def test_nan_score_in_noise_floor_is_refused(tmp_path, monkeypatch):
    path = tiny(tmp_path)
    monkeypatch.setattr(SyntheticTask, "evaluate", lambda self, *a: float("nan"))
    with pytest.raises(RuntimeError, match="not a finite score"):
        hpo.run_noise_floor(path)
    assert not (hpo.load_protocol(path).run_dir / "noise_floor_report.json").exists()


# ---------------------------------------------------------------- focus space lock

def test_focus_space_edit_needs_a_version_bump(tmp_path):
    path = tiny(tmp_path, {"focus.max_rounds": 1})
    _setup_noise_and_space(path)
    protocol = hpo.load_protocol(path)
    hpo.run_focus(path)
    edited = {**FOCUS_SPACE, "fixed": {"weight_decay": 1.0e-3, "dropout": 0.1}}
    write_focus_space(protocol, edited)
    with pytest.raises(RuntimeError, match="focus_space.yaml changed"):
        hpo.run_focus(path)
    write_focus_space(protocol, {**edited, "focus_version": 2})
    assert hpo.run_focus(path)["focus_version"] == 2


@pytest.mark.parametrize("change", ["missing", "extra"])
def test_focus_space_with_wrong_keys_is_refused(tmp_path, change):
    path = tiny(tmp_path)
    _setup_noise(path)
    fs = dict(FOCUS_SPACE)
    if change == "missing":
        del fs["explore_importance"]
    else:
        fs["notes"] = "my review"
    write_focus_space(hpo.load_protocol(path), fs)
    with pytest.raises(ValueError, match="expected exactly the keys"):
        hpo.run_focus(path)


# ---------------------------------------------------------------- direction: maximize

def test_maximize_protocol_end_to_end(tmp_path):
    edits = {"explore.trials_per_round": 20}
    mini = tiny(tmp_path / "min", edits)
    hpo.run_noise_floor(mini)
    twin = hpo.run_explore(mini)
    path = tiny(tmp_path / "max", {**edits, "task": "test_failures:MaxTask", "direction": "maximize"})
    hpo.run_noise_floor(path)
    explore = hpo.run_explore(path)
    # The score is the exact negation of the minimize twin's, so every Explore conclusion must be identical.
    assert explore["rounds"][-1]["ranked"] == twin["rounds"][-1]["ranked"]
    assert explore["proposal"] == twin["proposal"]
    assert explore["rounds"][-1]["ranked"][0] == "lr"
    lr_range = explore["proposal"]["tuned"]["lr"]
    assert lr_range["low"] < 1.0e-3 < lr_range["high"]
    protocol = hpo.load_protocol(path)
    fs_path = protocol.run_dir / "focus_space.yaml"
    fs = yaml.safe_load(fs_path.read_text(encoding="utf-8"))
    fs["variants"] = {"variant": ["A", "B"]}  # B is worse by far more than the noise
    fs_path.write_text(yaml.safe_dump(fs, sort_keys=False), encoding="utf-8")
    focus = hpo.run_focus(path)
    best_a = focus["variants"]["variant=A"]["rounds"][-1]["best_value"]
    best_b = focus["variants"]["variant=B"]["rounds"][-1]["best_value"]
    assert best_a > best_b
    confirm = hpo.run_confirm(path)
    assert confirm["chosen_config"]["variant"] == "A"
    stats = confirm["stats"]
    assert stats["mean"][confirm["chosen"]] == max(stats["mean"])
    assert 1.0e-4 <= confirm["chosen_config"]["lr"] <= 1.0e-2
    assert json.loads((protocol.run_dir / "chosen_config.json").read_text())["config"]["variant"] == "A"


# ---------------------------------------------------------------- resume and paths

def test_trial_left_running_is_failed_and_round_stays_full(tmp_path):
    path = tiny(tmp_path, {"explore.max_rounds": 1})
    hpo.run_noise_floor(path)
    protocol = hpo.load_protocol(path)
    crashed = optuna.create_study(study_name=protocol.study_name("explore", 0), storage=protocol.storage)
    crashed.ask()  # a trial started by a run that died before telling its result
    hpo.run_explore(path)
    trials = optuna.load_study(study_name=protocol.study_name("explore", 0), storage=protocol.storage).trials
    states = [t.state for t in trials]
    assert states[0] == optuna.trial.TrialState.FAIL
    assert states.count(optuna.trial.TrialState.COMPLETE) == protocol["explore"]["trials_per_round"]
    assert optuna.trial.TrialState.RUNNING not in states


def test_protocol_folder_with_spaces(tmp_path):
    path = tiny(tmp_path / "my tuning runs" / "proto v1", {"explore.max_rounds": 1})
    hpo.run_noise_floor(path)
    hpo.run_explore(path)
    protocol = hpo.load_protocol(path)
    assert " " in str(protocol.output_dir)
    assert (protocol.output_dir / "synthetic.db").exists()
    assert (protocol.run_dir / "focus_space.yaml").exists()


def test_task_base_class_cannot_be_used_unimplemented():
    with pytest.raises(TypeError):
        Task()
