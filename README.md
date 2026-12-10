# hpo-orchestrator

Three-stage, pre-registered hyperparameter tuning on [Optuna](https://optuna.org), for any project that
implements one small `Task` class. Every stop decision comes from rules written in a protocol file before
the first run, and every decision is logged with its reason.

1. **Explore**: random (or QMC) sampled rounds until the conclusions about which parameters matter stop changing.
2. **Focus**: TPE rounds over only the relevant parameters, on narrowed ranges, until the score plateaus.
3. **Confirm**: the top configurations re-run on fresh seeds, compared fold by fold; then a separate,
   single-use **test** evaluation.

Each stage is its own command. The tool never moves to the next stage or back to an earlier one by itself:
when a rule says "go back", it writes that recommendation into the stage report and stops.

## Install

From another project's environment:

```
pip install -e C:/path/to/hpo_orchestrator          # editable, follows local changes
pip install "git+<repo url>"                         # once the repo has a remote
```

Python 3.10+. Optional extras: `[auto]` (AutoSampler for Focus, pulls torch), `[terminator]` (OptunaHub
terminator as a secondary Focus stop signal), `[dev]` (tests and the scikit-learn example).

## Use

From Python, in your own project:

```python
import hpo_orchestrator as hpo

hpo.run_noise_floor("tuning/protocol.yaml")
hpo.run_explore("tuning/protocol.yaml")     # then review <output_dir>/p<version>/focus_space.yaml
hpo.run_focus("tuning/protocol.yaml")
hpo.run_confirm("tuning/protocol.yaml")
hpo.run_final_test("tuning/protocol.yaml", confirm_single_use=True)   # once per protocol version
```

Or from the command line (same functions):

```
hpo-orchestrator noise-floor --config tuning/protocol.yaml
hpo-orchestrator explore     --config tuning/protocol.yaml
hpo-orchestrator focus       --config tuning/protocol.yaml
hpo-orchestrator confirm     --config tuning/protocol.yaml
hpo-orchestrator analyze     --config tuning/protocol.yaml [--study NAME]
hpo-orchestrator test        --config tuning/protocol.yaml --confirm-single-use [--allow-repeat]
```

Every command can be re-run after a crash: it resumes from the stored studies and state files. A finished
stage is not re-run.

## How to make a project compatible

Write one class that subclasses `hpo_orchestrator.Task` (start from `examples/template_task.py`):

| method | what it does |
|---|---|
| `development_ids()` | IDs (int or str) of every non-test sample. Folds are built from these, once. |
| `groups()` *(optional)* | `{id: group_key}`; samples sharing a key always share a fold. |
| `strata()` *(optional)* | `{id: label}`; balances fold composition. |
| `evaluate(params, train_ids, val_ids, seed, fidelity)` | train on `train_ids`, return the validation score. |
| `final_evaluate(params, seed)` | train on all development data, return the test score. Only `test` calls it. |

Rules your Task must follow:

- **No leakage.** The orchestrator passes sample IDs, never data. Fit every scaler, imputer, feature
  selector or encoder on `train_ids` only, inside `evaluate`.
- **Seeding.** Set every random seed you control from the `seed` argument.
- **Return value.** A float, or a dict with a `"score"` key; other keys are saved on the trial as extra metrics.
- **Fidelity.** `fidelity` is your protocol's `explore.fidelity` dict (empty means full fidelity). Your Task
  decides what it means: fewer epochs, a data subset, and so on.
- The test data belongs to the Task. The orchestrator never sees it.

Then write a protocol file. Copy `examples/synthetic_protocol.yaml` and change it. Every field is required
unless marked optional; unknown fields are refused, so typos fail loudly.

| section | fields |
|---|---|
| top level | `project`, `protocol_version`, `task` (`module.path:ClassName`, importable from the working directory), `task_kwargs` (optional), `direction` (`minimize`/`maximize`), `output_dir` |
| `folds` | `path` (the saved fold file), `n_folds`, `seed` |
| `reference_config` | one complete configuration, used for the noise floor |
| `noise_floor` | `seeds` (at least two) |
| `search_space` | `{name: spec}`, spec = `{type: float\|int, low, high, log?, bounds?, when?}` or `{type: categorical, choices, when?}`. `bounds` caps widening; `when: {parent: value}` makes a parameter conditional |
| `explore` | `sampler` (`random`/`qmc`), `seed`, `trial_seeds`, `fidelity`, `variant_params` (optional), round size and cap, and every rule threshold |
| `focus` | `sampler` (`tpe`/`auto`), `seed`, `trial_seeds`, `lambda_std`, pruner settings, round size and cap, `top_k`, `plateau_rounds`, edge and widening settings, `importance_spearman_min`, `terminator` |
| `confirm` | `top_k`, `seeds` and `extra_seeds` (must not overlap Focus seeds), `tie_threshold`, `simplicity_order` |
| `test` | `seed`, `ledger` |

Paths are relative to the protocol file. In YAML write `1.0e-3`, not `1e-3`: PyYAML reads the second as text,
and the loader refuses it.

The example values are starting points calibrated on the synthetic Task (see "Calibration" below), not
recommendations for your project. No tuning value has a default in code.

## Honesty rules the tool enforces

- **Protocol lock.** The protocol's hash is stored in the study database on first use. A changed protocol is
  refused unless `protocol_version` goes up; the version is part of every study name, so old results stay.
- **Saved folds.** Built once (group-aware, optionally stratified) and reused by every stage. A Task whose IDs
  changed is refused rather than re-split.
- **One search space per study.** Every widening, dropped choice or narrowing starts a new study.
- **Explore never uses TPE and never narrows a range.** It may widen a range whose edge is being hit and drop
  a choice that is clearly behind.
- **The Focus space is locked too.** Explore writes `focus_space.yaml` for you to review. Its hash is stored
  when Focus first runs; after that, edits need a higher `focus_version` inside the file.
- **Early-pruned trials never count.** Focus follows the WilcoxonPruner docs and returns a pruned trial's
  partial mean, so the trial is stored as COMPLETE. It is marked `pruned_early=True` and excluded from every
  top-trial statistic, plateau check, Confirm candidate list, and from the pruner's own reference trial.
- **Single-use test.** `test` needs `--confirm-single-use`, appends to a ledger, and refuses a second use of
  the same protocol version unless `--allow-repeat` is passed (recorded as a repeat use). No command runs all
  stages, and nothing ever chains into `test`.

## Outputs

Under `<output_dir>/`: one SQLite database (`<project>.db`, study names `{project}_{stage}_r{round}_p{version}`),
and per protocol version a folder `p<version>/` with `<stage>_report.json`, `<stage>_summary.md`, state files,
`focus_space.yaml`, `chosen_config.json` and HTML plots under `analysis/`. Browse studies with
`optuna-dashboard sqlite:///<path to db>`.

Interactions between parameters are not judged automatically: open the contour plots.

## Calibration and known limits

Checked on 2026-12-09 against Optuna 5.1.0, using the synthetic Task over sampler seeds 0–5:

- Explore ranked the learning rate first and dropout not relevant on every seed; Focus landed within a
  factor of 2 of the true optimum on every seed; one seed reached the Explore round cap instead of settling.
- Edge rule: the handoff's starting values (outer 5% band, more than 10% of top trials) fired on a single
  trial whenever the top set had fewer than 10 trials. The examples use a 10% band and 25%: a range missing
  the optimum puts about half the top trials in the band.
- Choice comparison in Explore uses a bootstrap interval over trials (`variant_confidence`,
  `variant_bootstrap`). Comparing raw top-trial medians against the noise floor dropped the better choice
  on one seed, because which choice drew good values of the other parameters mattered far more than
  evaluation noise. A choice with truly no effect can stay "undecided" until the round cap.
- fANOVA (the global importance view) can credit a parameter with no effect when, in a small sample, it
  happens to correlate with an important one. The rules use the top-quantile (PED-ANOVA) view.
- The OptunaHub terminator is optional and was not exercised here: it downloads code from OptunaHub at
  run time, and its `Terminator` interface is assumed from core Optuna's, not verified.

## Development

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]" ruff
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -m ruff check hpo_orchestrator tests examples
```
