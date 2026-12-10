import copy
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # so protocols can name examples.*:Task


def write_protocol(tmp: Path, base: str, edits: dict | None = None) -> Path:
    """Copy an example protocol into ``tmp`` with ``edits`` ({"section.key": value}) applied."""
    data = copy.deepcopy(yaml.safe_load((ROOT / "examples" / base).read_text(encoding="utf-8")))
    for dotted, value in (edits or {}).items():
        node = data
        *path, last = dotted.split(".")
        for k in path:
            node = node[k]
        node[last] = value
    tmp.mkdir(parents=True, exist_ok=True)
    out = tmp / "protocol.yaml"
    out.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return out


@pytest.fixture(scope="session")
def synthetic_run(tmp_path_factory):
    """Full synthetic pipeline once: noise floor, explore, then (as the human checkpoint) keep both
    variants in the Focus space so Focus runs one study per variant, then focus and confirm."""
    import hpo_orchestrator as hpo

    path = write_protocol(tmp_path_factory.mktemp("synthetic"), "synthetic_protocol.yaml")
    hpo.run_noise_floor(path)
    explore = hpo.run_explore(path)
    protocol = hpo.load_protocol(path)
    fs_path = protocol.run_dir / "focus_space.yaml"
    fs = yaml.safe_load(fs_path.read_text(encoding="utf-8"))
    fs["variants"] = {"variant": ["A", "B"]}
    fs_path.write_text(yaml.safe_dump(fs, sort_keys=False), encoding="utf-8")
    focus = hpo.run_focus(path)
    confirm = hpo.run_confirm(path)
    return {"path": path, "protocol": protocol, "explore": explore, "focus": focus, "confirm": confirm}
