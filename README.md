# hpo-orchestrator

[![PyPI](https://img.shields.io/pypi/v/hpo-orchestrator)](https://pypi.org/project/hpo-orchestrator/)
[![Tests](https://github.com/IcaroBernardes/hpo_orchestrator/actions/workflows/tests.yml/badge.svg)](https://github.com/IcaroBernardes/hpo_orchestrator/actions/workflows/tests.yml)
[![Python](https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2FIcaroBernardes%2Fhpo_orchestrator%2Fmaster%2Fpyproject.toml)](https://pypi.org/project/hpo-orchestrator/)
[![License](https://img.shields.io/pypi/l/hpo-orchestrator)](https://github.com/IcaroBernardes/hpo_orchestrator/blob/master/LICENSE)

A Python package that tunes the hyperparameters of a machine-learning model in a way you can defend
afterwards. It runs on [Optuna](https://optuna.org) and works with any project: you write one small `Task`
class that trains your model on the sample IDs it is given and returns a score.

You write the rules before the first run, in a protocol file: the search space, how many rounds, and when
to stop. The tool follows them and logs every decision with its reason. It refuses a changed protocol
unless you raise its version, keeps the data folds fixed, and lets you touch the test set only once.

Tuning happens in three stages, each run by its own command:

1. **Explore**: random rounds until the conclusions about which parameters matter stop changing.
2. **Focus**: guided search over only the parameters that matter, on narrowed ranges, until the score
   stops improving.
3. **Confirm**: the best configurations re-run on fresh seeds and compared, then one single-use **test**
   evaluation.

The tool never moves from one stage to the next on its own. When a rule says "go back", the tool writes
that into the stage report and stops.

## Install

Python 3.10 or newer.

```
pip install hpo-orchestrator
```

For the latest development version: `pip install "git+https://github.com/IcaroBernardes/hpo_orchestrator.git"`.
What changed in each release is in [NEWS.md](https://github.com/IcaroBernardes/hpo_orchestrator/blob/master/NEWS.md).

Optional extras, added in brackets (for example `pip install "hpo-orchestrator[terminator]"`):

- `auto`: AutoSampler for Focus (pulls in torch);
- `terminator`: OptunaHub terminator as an extra stop signal in Focus;
- `dev`: pytest, to run the tests.

## Use

1. Write your `Task` class. Start from
   [`examples/template_task.py`](https://github.com/IcaroBernardes/hpo_orchestrator/blob/master/examples/template_task.py).
2. Write your protocol file. Copy
   [`examples/synthetic_protocol.yaml`](https://github.com/IcaroBernardes/hpo_orchestrator/blob/master/examples/synthetic_protocol.yaml)
   and change it.
3. Run the stages in order, from Python:

```python
import hpo_orchestrator as hpo

hpo.run_noise_floor("tuning/protocol.yaml")
hpo.run_explore("tuning/protocol.yaml")     # then review <output_dir>/p<version>/focus_space.yaml
hpo.run_focus("tuning/protocol.yaml")
hpo.run_confirm("tuning/protocol.yaml")
hpo.run_final_test("tuning/protocol.yaml", confirm_single_use=True)   # once per project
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

You can re-run any command after a crash. It resumes from what was saved and does not re-run a finished
stage.

The [guide](https://github.com/IcaroBernardes/hpo_orchestrator/blob/master/docs/GUIDE.md) covers the rest: the full `Task` contract, every protocol field, the rules the
tool enforces, the files it writes, how the example values were calibrated, and how to set up development.
