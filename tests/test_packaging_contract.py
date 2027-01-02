"""Packaging contract for the un-split viva-island-biogeography distribution.

The merged repo ships ONE distribution (`viva-island-biogeography`) whose DEFAULT
install is simulator-only: `import viva_island_biogeography` must pull zero
investigation framework. The framework (vivarium-workbench + viva-discovery-engine)
lives in the `[workspace]` extra. These tests pin that invariant.
"""

import pathlib
import tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
PY = ROOT / "pyproject.toml"


def _cfg():
    return tomllib.loads(PY.read_text())


def test_distribution_is_viva_island_biogeography():
    assert _cfg()["project"]["name"] == "viva-island-biogeography"


def test_core_install_is_framework_free():
    core = " ".join(_cfg()["project"]["dependencies"])
    assert "vivarium-workbench" not in core
    assert "viva-discovery-engine" not in core
    assert "viva-island-biogeography-sim" not in core


def test_framework_lives_in_workspace_extra():
    ws = " ".join(_cfg()["project"]["optional-dependencies"]["workspace"])
    assert "vivarium-workbench" in ws
    assert "viva-discovery-engine" in ws


def test_package_is_shipped():
    assert _cfg()["tool"]["hatch"]["build"]["targets"]["wheel"]["packages"] == [
        "viva_island_biogeography"
    ]


def test_dockerfile_installs_the_package():
    """Container runs `vivarium-workbench serve`; studies reference composites by
    dotted path (viva_island_biogeography.*). viva_island_biogeography is now the
    ROOT project, so `uv sync --no-install-project` would skip it and import would
    fail at serve time. The image must install it."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    sync_lines = [
        ln.strip()
        for ln in dockerfile.splitlines()
        if "uv sync" in ln and not ln.strip().startswith("#")
    ]
    assert sync_lines, "Dockerfile has no `uv sync` step"
    assert all(
        "--no-install-project" not in ln for ln in sync_lines
    ), f"Dockerfile uv sync must install the root package, got: {sync_lines}"
