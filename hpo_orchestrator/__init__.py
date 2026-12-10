"""Three-stage, pre-registered hyperparameter tuning on Optuna, for any project that implements ``Task``.

Python use (each call is one stage; the CLI wraps the same functions)::

    import hpo_orchestrator as hpo
    hpo.run_noise_floor("protocol.yaml")
    hpo.run_explore("protocol.yaml")      # then review focus_space.yaml
    hpo.run_focus("protocol.yaml")
    hpo.run_confirm("protocol.yaml")
    hpo.run_final_test("protocol.yaml", confirm_single_use=True)
"""

from importlib.metadata import version

from .analyze import run_analysis
from .common import run_noise_floor
from .confirm import run_confirm, run_final_test
from .explore import run_explore
from .focus import run_focus
from .protocol import Protocol, load_protocol
from .task import Task

__version__ = version("hpo-orchestrator")  # single source: pyproject.toml
__all__ = ["Task", "Protocol", "load_protocol", "run_noise_floor", "run_explore", "run_focus", "run_confirm",
           "run_final_test", "run_analysis"]
