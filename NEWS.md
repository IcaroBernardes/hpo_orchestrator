# hpo-orchestrator 0.1.1 (2026-12-10)

First release on PyPI: `pip install hpo-orchestrator`. No change in behaviour from 0.1.0.

- Released under the MIT license.
- Package metadata (author, links, keywords) and README links that work on PyPI.

# hpo-orchestrator 0.1.0 (2026-12-10)

First release.

## What it does

- Tunes any model that implements the `Task` interface: one class that trains on the sample IDs it is
  given and returns a score.
- Reads every rule from a YAML protocol file written before the first run, and refuses a changed protocol
  unless its version is raised.
- Runs in stages, each its own command or Python call, never moving to the next stage on its own:
  `noise-floor`, `explore`, `focus`, `confirm`, a single-use `test`, and `analyze` for reports on any study.
- Explore: random rounds until the conclusions about which parameters matter stop changing (importance
  ranking, choice comparison, edge widening and a bootstrap plateau rule).
- Focus: guided search over the parameters that matter, on narrowed ranges, until the score stops
  improving; optional AutoSampler (`auto` extra) and OptunaHub terminator (`terminator` extra).
- Confirm: re-runs the best configurations on fresh seeds and compares them; the test set is evaluated
  once, and the use is recorded before the evaluation.
- Keeps data folds fixed in a saved fold file, and refuses it if the Task's groups or `folds.seed` change.
- Resumes any command after a crash without re-running finished work; refills failed trials up to a cap.
- Refuses NaN or infinite scores, malformed protocols and mistyped task specs with a message.
- Ships a synthetic and a scikit-learn example, each with a calibrated protocol, and a `Task` template.

## Requirements

- Python 3.10 or newer; tested on 3.10, 3.12, 3.13 and 3.14.
- Optuna 4 or 5; scikit-learn is required (Explore's fANOVA importances use it).

## Known limits

See "Calibration and known limits" in [docs/GUIDE.md](docs/GUIDE.md). In short: a choice with no effect
can stay undecided until the round cap, the importance-ranking rule can flip when near-zero importances
swap places, and the OptunaHub terminator was not exercised.
