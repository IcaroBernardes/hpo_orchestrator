"""Per-stage JSON reports, markdown summaries and small state files."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, json.dumps(data, indent=2, default=str))


def read_json(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def fmt(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.4g}"
    if isinstance(x, dict):
        return ", ".join(f"{k}={fmt(v)}" for k, v in x.items())
    if isinstance(x, (list, tuple)):
        return "[" + ", ".join(fmt(v) for v in x) + "]"
    return str(x)


def rule(holds: bool, measured: Any, threshold: Any, note: str = "") -> dict:
    return {"holds": bool(holds), "measured": measured, "threshold": threshold, "note": note}


def rules_table(rules: dict[str, dict]) -> list[str]:
    lines = ["| rule | holds | measured | threshold | note |", "|---|---|---|---|---|"]
    for name, r in rules.items():
        lines.append(f"| {name} | {'yes' if r['holds'] else 'no'} | {fmt(r['measured'])} | "
                     f"{fmt(r['threshold'])} | {r.get('note', '')} |")
    return lines


def write_report(run_dir: Path, stage: str, data: dict, summary_lines: list[str]) -> Path:
    """Write ``{stage}_report.json`` and ``{stage}_summary.md``; return the markdown path."""
    write_json(run_dir / f"{stage}_report.json", data)
    md = run_dir / f"{stage}_summary.md"
    _atomic_write(md, "\n".join(summary_lines) + "\n")
    return md
