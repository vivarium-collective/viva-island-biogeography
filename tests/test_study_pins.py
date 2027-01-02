"""Every study pins the merged distribution at the current package version.

Mirrors the L2 `simulator-pin` audit: each `workspace/studies/*/study.yaml` must
record `simulator.package == "viva-island-biogeography"` and a `ref` equal (as a
string) to this repo's `project.version`.
"""

import pathlib
import tomllib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
STUDIES = sorted((ROOT / "workspace" / "studies").glob("*/study.yaml"))


def test_studies_exist():
    assert STUDIES, "no workspace/studies/*/study.yaml found"


def test_every_study_pins_merged_dist_at_current_version():
    for s in STUDIES:
        sim = yaml.safe_load(s.read_text()).get("simulator", {})
        assert sim.get("package") == "viva-island-biogeography", f"{s}: package={sim.get('package')}"
        assert str(sim.get("ref")) == VERSION, f"{s}: ref={sim.get('ref')} != {VERSION}"
