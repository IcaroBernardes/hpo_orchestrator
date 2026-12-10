# hpo-orchestrator guide

What a project must provide, what the protocol file holds, the rules the tool enforces, what it writes, and
how its defaults were calibrated. For what the package is and how to install it, see the [README](../README.md).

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
| `focus` | `sampler` (`tpe`/`auto`), `seed`, `trial_seeds`, `lambda_std`, pruner settings, round size and cap, `top_k`, `plateau_rounds`, `edge_band`, `edge_max_fraction` (the fraction of the top-k trials in the band that counts as an edge hit), `widen_factor`, `importance_spearman_min`, `terminator` |
| `confirm` | `top_k`, `seeds` and `extra_seeds` (must not overlap Focus seeds), `tie_threshold`, `simplicity_order` |
| `test` | `seed`, `ledger` |

Paths are relative to the protocol file. In YAML write `1.0e-3`, not `1e-3`: PyYAML reads the second as text,
and the loader refuses it.

The example values are starting points calibrated on the synthetic Task (see "Calibration" below), not
recommendations for your project. No tuning value has a default in code.

## Honesty rules the tool enforces

- **Protocol lock.** The protocol's hash is stored in the study database on first use. A changed protocol is
  refused unless `protocol_version` goes up; the version is part of every study name, so old results stay.
  The lock lives in `<output_dir>/<project>.db`, so a protocol that also changes `output_dir` or `project`
  starts a fresh database and is not checked against the old one.
- **Saved folds.** Built once (group-aware, optionally stratified) and reused by every stage. A Task whose IDs
  changed is refused rather than re-split, and so is a Task whose current groups the saved folds would split,
  or a protocol whose `folds.n_folds` or `folds.seed` differs from the saved file.
- **Failed trials are replaced.** A trial whose score is NaN or infinite is refilled so the round keeps its
  size, until a round has seen as many failures as its `trials_per_round`; then it stops short. Each round's
  report records `n_failed`.
- **One search space per study.** Every widening, dropped choice or narrowing starts a new study. When an
  Explore round only drops choices, the earlier trials with surviving choices are copied into the new study
  (marked `carried_from`): the numeric ranges are unchanged, so importances are still computed over trials
  from one range per parameter. A widening starts from an empty study.
- **Explore never uses TPE and never narrows a range.** It may widen a range whose edge is being hit and drop
  a choice that is clearly behind.
- **The Focus space is locked too.** Explore writes `focus_space.yaml` for you to review. Its hash is stored
  when Focus first runs; after that, edits need a higher `focus_version` inside the file.
- **Early-pruned trials never count.** Focus follows the WilcoxonPruner docs and returns a pruned trial's
  partial mean, so the trial is stored as COMPLETE. It is marked `pruned_early=True` and excluded from every
  top-trial statistic, plateau check, Confirm candidate list, and from the pruner's own reference trial.
- **Confirm follows Focus.** Confirm refuses to run when Focus recommended going back (to Explore) for any
  variant, or when Focus hasn't finished.
- **Single-use test.** `test` needs `--confirm-single-use`, appends to a ledger, and refuses any further use of
  the project's test set, under any protocol version, unless `--allow-repeat` is passed (recorded as a repeat use). No command runs all
  stages, and nothing ever chains into `test`.

## Outputs

Under `<output_dir>/`: one SQLite database (`<project>.db`, study names `{project}_{stage}_r{round}_p{version}`),
and per protocol version a folder `p<version>/` with `<stage>_report.json`, `<stage>_summary.md`, state files,
`focus_space.yaml`, `chosen_config.json` and HTML plots under `analysis/<stage>/` (one folder per Focus study).
Focus and Confirm files carry the Focus space version (`focus_f<fv>_*`, `confirm_f<fv>_*`), and
`chosen_config.json` records the `focus_version` it came from. Each test use writes two ledger lines: `status:
started` before the test data is touched (so a crash still counts as a use), then `status: completed` with
the score. Browse studies with `optuna-dashboard sqlite:///<path to db>`.

Interactions between parameters are not judged automatically: open the contour plots.

## Calibration and known limits

Checked on 2026-12-09 against Optuna 5.1.0, using the synthetic Task over sampler seeds 0–5:

- Explore ranked the learning rate first, dropout not relevant, and kept only the better choice on every
  seed; all six settled before the 10-round cap (4 to 10 rounds; seed 1 used all 10). Focus landed within
  a factor of 1.25 of the true optimum on every seed. On held-out seeds 6–11 the conclusions were the same,
  but 2 of 6 reached the round cap (one on the choice rule, one on the importance-ranking rule, whose
  Spearman threshold flips when near-zero importances swap places). With the learning-rate range set to
  exclude the optimum, Explore widened it on 6 of 6 seeds within 3 rounds.
- Plateau in Explore is judged against sampling, not only evaluation noise (`plateau_confidence`,
  `plateau_bootstrap`): it holds unless the whole bootstrap interval of the top-quantile median's change is
  above the noise floor. The plain "gain below the noise floor" rule almost never held under random
  sampling, because new lucky draws keep moving that median by more than the (small) noise floor. The
  bootstrap resamples the current pool and recomputes both medians from the same resample, so the overlap
  between rounds is kept; after a widening the previous median is used as a fixed value.
- Noise floor: the spread of the reference configuration's mean score across seeds, divided by the square
  root of the number of seeds each trial averages over (`trial_seeds`). This is a deliberate departure from
  the plain spread across seeds: a trial's score averages over its seeds, so its noise is smaller.
- Choice comparison margin: `variant_drop_margin: 1.0` (behind by more than one noise floor, as the
  original spec words it). The interval is set by sampling, so the margin barely matters; 2.0 left seed 1
  at the round cap.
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
  run time. Its package page (checked 2026-12-09) documents `Terminator().should_terminate(study)`, the call
  used here.

## Development

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev]" ruff
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe -m ruff check hpo_orchestrator tests examples
```

To release: set `version` in `pyproject.toml` (the only place it is written; `hpo_orchestrator.__version__`
reads it from the installed package), add a section at the top of `NEWS.md`, update the pinned tag in the
README install line, commit, then tag and push:

```
git tag -a vX.Y.Z -m "hpo-orchestrator X.Y.Z"
git push origin vX.Y.Z
```

Then publish a GitHub release for the tag. Publishing it runs `.github/workflows/publish.yml`, which builds the
package and uploads it to PyPI through trusted publishing (no token). Running that workflow by hand from the
Actions tab uploads to TestPyPI instead, for a trial; TestPyPI also refuses a version it already has.

One-time setup on each of pypi.org and test.pypi.org: under "Publishing", add a pending publisher with
owner `IcaroBernardes`, repository `hpo_orchestrator`, workflow `publish.yml`, and environment `pypi`
(PyPI) or `testpypi` (TestPyPI).
