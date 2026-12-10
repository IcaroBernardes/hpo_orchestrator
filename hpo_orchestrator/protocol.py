"""Protocol file: loading, validation, hashing and the version lock."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import optuna
import yaml

from .space import check_complete, validate_space

NUM = (int, float)
# section -> {key: type}. Every threshold is required: no tuning value has a default in code.
SCHEMA: dict[str, dict[str, Any]] = {
    "": {"project": str, "protocol_version": int, "task": str, "direction": str, "output_dir": str,
         "folds": dict, "reference_config": dict, "noise_floor": dict, "search_space": dict,
         "explore": dict, "focus": dict, "confirm": dict, "test": dict},
    "folds": {"path": str, "n_folds": int, "seed": int},
    "noise_floor": {"seeds": list},
    "explore": {"sampler": str, "seed": int, "trial_seeds": list, "fidelity": dict,
                "trials_per_round": int, "max_rounds": int, "top_quantile": NUM, "plateau_quantile": NUM,
                "top_k": int, "spearman_min": NUM, "edge_band": NUM, "edge_max_fraction": NUM,
                "region_shift_max": NUM, "widen_factor": NUM, "relevance_min": NUM, "focus_margin": NUM,
                "variant_drop_margin": NUM, "variant_confidence": NUM, "variant_bootstrap": int,
                "plateau_confidence": NUM, "plateau_bootstrap": int, "importance_seeds": int, "bootstrap": int},
    "focus": {"sampler": str, "seed": int, "trial_seeds": list, "lambda_std": NUM, "use_pruner": bool,
              "pruner_p_threshold": NUM, "trials_per_round": int, "max_rounds": int, "top_k": int,
              "plateau_rounds": int, "edge_band": NUM, "edge_max_fraction": NUM, "widen_factor": NUM,
              "importance_spearman_min": NUM, "terminator": bool},
    "confirm": {"top_k": int, "seeds": list, "extra_seeds": list, "tie_threshold": NUM,
                "simplicity_order": list},
    "test": {"seed": int, "ledger": str},
}
OPTIONAL = {"": {"task_kwargs": dict, "description": str}, "explore": {"variant_params": list}}


def _check_section(name: str, data: dict) -> None:
    where = name or "top level"
    required, optional = SCHEMA[name], OPTIONAL.get(name, {})
    missing = set(required) - set(data)
    unknown = set(data) - set(required) - set(optional)
    if missing:
        raise ValueError(f"protocol {where}: missing keys {sorted(missing)}")
    if unknown:
        raise ValueError(f"protocol {where}: unknown keys {sorted(unknown)}")
    for key, typ in {**required, **optional}.items():
        if key in data and (not isinstance(data[key], typ) or (typ is not bool and isinstance(data[key], bool))):
            raise ValueError(f"protocol {where}.{key}: wrong type {type(data[key]).__name__}")


def validate(data: dict) -> None:
    for section in SCHEMA:
        _check_section(section, data if section == "" else data[section])
    if data["direction"] not in ("minimize", "maximize"):
        raise ValueError("direction must be 'minimize' or 'maximize'")
    space = data["search_space"]
    validate_space(space)
    check_complete(space, data["reference_config"], "reference_config")
    ex, fo, co = data["explore"], data["focus"], data["confirm"]
    if ex["sampler"] not in ("random", "qmc"):  # TPE would bias the importance estimates
        raise ValueError("explore.sampler must be 'random' or 'qmc'")
    if fo["sampler"] not in ("tpe", "auto"):
        raise ValueError("focus.sampler must be 'tpe' or 'auto'")
    for name in ex.get("variant_params", []):
        if space.get(name, {}).get("type") != "categorical":
            raise ValueError(f"explore.variant_params: {name} is not a categorical parameter")
    overlap = set(fo["trial_seeds"]) & (set(co["seeds"]) | set(co["extra_seeds"]))
    if overlap:
        raise ValueError(f"confirm seeds must not be used in focus: {sorted(overlap)}")
    for rule in co["simplicity_order"]:
        if not isinstance(rule, dict):
            raise ValueError(f"confirm.simplicity_order: each entry is {{param, simpler|order}}, got {rule!r}")
        if rule.get("param") not in space:
            raise ValueError(f"confirm.simplicity_order: unknown parameter {rule.get('param')!r}")
        if not (rule.get("simpler") in ("lower", "higher") or isinstance(rule.get("order"), list)):
            raise ValueError(f"simplicity_order for {rule['param']}: give simpler: lower|higher, or order: [...]")


def sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.resolve().as_posix()}"


def content_hash(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def lock_hash(storage: str, study_name: str, digest: str, what: str, bump: str) -> None:
    """Store ``digest`` on first use; refuse if a later run brings different content."""
    study = optuna.create_study(study_name=study_name, storage=storage, load_if_exists=True)
    stored = study.user_attrs.get("hash")
    if stored is None:
        study.set_user_attr("hash", digest)
    elif stored != digest:
        raise RuntimeError(f"{what} changed since its first run under this version. "
                           f"Bump {bump} to run a changed {what}; the old results stay under the old version.")


class Protocol:
    """A loaded, validated protocol file."""

    def __init__(self, data: dict, path: Path):
        self.data = data
        self.path = Path(path).resolve()
        self.hash = content_hash(data)

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    @property
    def project(self) -> str:
        return self.data["project"]

    @property
    def version(self) -> int:
        return self.data["protocol_version"]

    @property
    def maximize(self) -> bool:
        return self.data["direction"] == "maximize"

    def goodness(self, value: float) -> float:
        """Higher is better, whatever the direction."""
        return value if self.maximize else -value

    def resolve(self, rel: str) -> Path:
        """Paths in the protocol are relative to the protocol file's folder."""
        return (self.path.parent / rel).resolve()

    @property
    def output_dir(self) -> Path:
        out = self.resolve(self.data["output_dir"])
        out.mkdir(parents=True, exist_ok=True)
        return out

    @property
    def run_dir(self) -> Path:
        out = self.output_dir / f"p{self.version}"
        out.mkdir(parents=True, exist_ok=True)
        return out

    @property
    def storage(self) -> str:
        return sqlite_url(self.output_dir / f"{self.project}.db")

    def study_name(self, stage: str, round_: int) -> str:
        return f"{self.project}_{stage}_r{round_}_p{self.version}"

    def lock(self) -> None:
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        lock_hash(self.storage, f"{self.project}_protocol_p{self.version}", self.hash,
                  "protocol", "protocol_version")


def load_protocol(path: str | Path, lock: bool = True) -> Protocol:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: protocol must be a mapping")
    validate(data)
    protocol = Protocol(data, path)
    if lock:
        protocol.lock()
    return protocol
