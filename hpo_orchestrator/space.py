"""Search spaces declared as data: suggest, positions, widen, narrow.

A space is a dict ``{name: spec}``. A spec is one of:
  {type: float, low, high, log?: bool, bounds?: [min, max], when?: {parent: value | [values]}}
  {type: int,   low, high, log?: bool, bounds?: [min, max], when?: ...}
  {type: categorical, choices: [...], when?: ...}
``bounds`` limits how far widening may go. ``when`` makes a parameter active only when its parent
parameter has one of the given values (parents must be declared before children).
"""

from __future__ import annotations

import math
from typing import Any

import optuna

NUMERIC = ("float", "int")
_KEYS = {"float": {"type", "low", "high", "log", "bounds", "when"},
         "int": {"type", "low", "high", "log", "bounds", "when"},
         "categorical": {"type", "choices", "when"}}


def validate_space(space: dict[str, dict], known: tuple[str, ...] = ()) -> None:
    """``known``: names defined outside this space (fixed values) that ``when`` may refer to."""
    if not space:
        raise ValueError("search space is empty")
    seen: list[str] = list(known)
    for name, spec in space.items():
        kind = spec.get("type") if isinstance(spec, dict) else None
        if kind not in _KEYS:
            raise ValueError(f"{name}: type must be float, int or categorical")
        extra = set(spec) - _KEYS[kind]
        if extra:
            raise ValueError(f"{name}: unknown keys {sorted(extra)}")
        if kind in NUMERIC:
            for key in ("low", "high"):
                if isinstance(spec.get(key), bool) or not isinstance(spec.get(key), (int, float)):
                    # PyYAML reads 1e-3 as a string; 1.0e-3 is a number
                    raise ValueError(f"{name}.{key} must be a number (in YAML write 1.0e-3, not 1e-3)")
            if not spec["low"] < spec["high"]:
                raise ValueError(f"{name}: low must be below high")
            if spec.get("log") and spec["low"] <= 0:
                raise ValueError(f"{name}: log scale needs low > 0")
            if "bounds" in spec:
                lo, hi = spec["bounds"]
                if not (lo <= spec["low"] and spec["high"] <= hi):
                    raise ValueError(f"{name}: bounds must contain [low, high]")
        elif not spec.get("choices"):
            raise ValueError(f"{name}: categorical needs a non-empty choices list")
        for parent in spec.get("when", {}):
            if parent not in seen:
                raise ValueError(f"{name}: 'when' parent {parent!r} must be declared before it")
        seen.append(name)


def is_active(spec: dict, params: dict[str, Any]) -> bool:
    for parent, allowed in spec.get("when", {}).items():
        allowed = allowed if isinstance(allowed, list) else [allowed]
        if parent not in params or params[parent] not in allowed:
            return False
    return True


def suggest(trial: optuna.Trial, space: dict[str, dict], fixed: dict[str, Any] | None = None) -> dict[str, Any]:
    """Sample every active parameter of ``space``; ``fixed`` values are merged in first (not sampled)."""
    params = dict(fixed or {})
    for name, spec in space.items():
        if not is_active(spec, params):
            continue
        kind = spec["type"]
        if kind == "float":
            params[name] = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "int":
            params[name] = trial.suggest_int(name, int(spec["low"]), int(spec["high"]), log=spec.get("log", False))
        else:
            params[name] = trial.suggest_categorical(name, spec["choices"])
    return params


def check_complete(space: dict[str, dict], config: dict[str, Any], what: str) -> None:
    """Raise if ``config`` misses an active parameter or names an unknown one."""
    unknown = set(config) - set(space)
    if unknown:
        raise ValueError(f"{what}: unknown parameters {sorted(unknown)}")
    for name, spec in space.items():
        if is_active(spec, config) and name not in config:
            raise ValueError(f"{what}: missing value for {name}")
        value = config.get(name)
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if name in config and spec["type"] in NUMERIC and not is_number:
            raise ValueError(f"{what}: {name} must be a number (in YAML write 1.0e-3, not 1e-3)")


def _t(spec: dict, x: float) -> float:
    return math.log10(x) if spec.get("log") else float(x)


def _inv(spec: dict, y: float) -> float:
    return 10**y if spec.get("log") else y


def position(spec: dict, x: float) -> float:
    """Position of ``x`` within the range, 0 at low and 1 at high, on the log scale for log parameters."""
    lo, hi = _t(spec, spec["low"]), _t(spec, spec["high"])
    return (_t(spec, x) - lo) / (hi - lo)


def width(spec: dict) -> float:
    return _t(spec, spec["high"]) - _t(spec, spec["low"])


def _cast(spec: dict, low: float, high: float) -> dict:
    out = dict(spec)
    if spec["type"] == "int":
        low, high = math.floor(low), math.ceil(high)
    else:
        # shortcut: rounds to 6 significant digits for readable files; fine for any range wider than ~1e-5 relative
        low, high = float(f"{low:.6g}"), float(f"{high:.6g}")
    out["low"], out["high"] = low, high
    return out


def widen(spec: dict, side: str, factor: float) -> dict | None:
    """Move one edge ('low' or 'high') outward by ``factor`` x the current width.

    Clipped to ``bounds`` when declared. Returns None when that edge is already at its bound.
    """
    lo, hi = _t(spec, spec["low"]), _t(spec, spec["high"])
    step = factor * (hi - lo)
    if side == "low":
        new_lo, new_hi = lo - step, hi
    else:
        new_lo, new_hi = lo, hi + step
    low, high = _inv(spec, new_lo), _inv(spec, new_hi)
    if "bounds" in spec:  # no implicit floor otherwise: declare `bounds` to keep a parameter non-negative
        low, high = max(low, spec["bounds"][0]), min(high, spec["bounds"][1])
    out = _cast(spec, low, high)
    if spec["type"] == "int" and spec.get("log"):
        out["low"] = max(out["low"], 1)
    if (out["low"], out["high"]) == (spec["low"], spec["high"]):
        return None
    return out


def narrow(spec: dict, values: list[float], margin: float, outer: dict) -> dict:
    """Range spanning ``values`` widened by ``margin`` x their spread on each side, clipped to ``outer``'s range.

    A zero spread falls back to ``margin`` x the outer width, so the range never collapses to a point.
    """
    ts = [_t(spec, v) for v in values]
    lo, hi = min(ts), max(ts)
    pad = margin * ((hi - lo) or width(outer))
    lo = max(lo - pad, _t(outer, outer["low"]))
    hi = min(hi + pad, _t(outer, outer["high"]))
    out = _cast(spec, _inv(spec, lo), _inv(spec, hi))
    out["low"] = max(out["low"], outer["low"])
    out["high"] = min(out["high"], outer["high"])
    if spec["type"] == "int" and out["low"] == out["high"]:
        out["high"] = min(out["low"] + 1, outer["high"])
        out["low"] = out["high"] - 1
    return out


def to_transformed(spec: dict, x: float) -> float:
    return _t(spec, x)
