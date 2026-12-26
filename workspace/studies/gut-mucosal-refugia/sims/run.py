#!/usr/bin/env python3
"""Canonical run for the ``gut-mucosal-refugia`` study.

Do crypt/mucus refugia confer colonization resistance? One gut site is modelled
as a coupled lumen + crypt/mucus refugium (:class:`MucosalRefugiumProcess`) and
driven through a washout / antibiotic **pulse**. The sheltered refugium should
survive the pulse and keep reseeding the lumen (lee2013bacterial; tropini2017gut);
a non-protective refugium (high ``refugium_extinction``, ``reseed_rate`` 0) is the
matched control. This connects SPATIAL organization (a low-flow crypt refuge) to
FUNCTION (resistance to a perturbation + a higher standing richness).

Measured on a seed ensemble:
* ``baseline_lift`` = steady-state lumen richness with the refugium / without — the
  spatial refuge raises luminal richness;
* ``resistance_ratio`` = lumen richness at the pulse trough with the refugium /
  without — the refugium keeps the lumen seeded through the perturbation
  (colonization resistance).

Run from the workspace root::

    python workspace/studies/gut-mucosal-refugia/sims/run.py
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np
from process_bigraph import Composite, gather_emitter_results

STUDY_DIR = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = STUDY_DIR.parents[2]

from viva_island_biogeography.core import build_core
from viva_island_biogeography.composites.refugium import build_refugium_document
from viva_island_biogeography.composites import refugium as rviz
from viva_island_biogeography import viz

try:
    from vivarium_workbench.lib.run_history_ledger import append_run_history
except Exception:  # pragma: no cover
    append_run_history = None
try:
    from vivarium_workbench.lib.run_viz import mirror_viz_dir
except Exception:  # pragma: no cover
    mirror_viz_dir = None

SPEC_ID = "viva_island_biogeography.composites.refugium.refugium_rescue"
STUDY_SLUG = "gut-mucosal-refugia"
INVESTIGATION_SLUG = "island-biogeography"

STEPS = 300
PULSE = (150, 180)
SEED = 1
N_SEEDS = 6
BASE = (100, 149)          # pre-pulse steady window
RECOVER = (260, 300)       # post-pulse window

# refuge vs matched control (a parameter swap: a non-protective crypt)
REFUGE = dict(refugium_extinction=0.02, reseed_rate=0.25)
CONTROL = dict(refugium_extinction=0.8, reseed_rate=0.0)

# Outcome gates
RESISTANCE_RATIO_MIN = 1.5   # refugium must keep the lumen clearly better seeded through the pulse
BASELINE_LIFT_MIN = 1.2      # refugium must raise steady-state luminal richness


def _run(core, cfg, seed):
    doc = build_refugium_document(pulse_start=PULSE[0], pulse_end=PULSE[1], seed=seed, **cfg)
    sim = Composite({"state": doc}, core=core)
    sim.run(float(STEPS))
    rows = gather_emitter_results(sim)[("emitter",)]
    return (np.array([r["lumen_richness"] for r in rows], dtype=float),
            np.array([r["refugium_richness"] for r in rows], dtype=float))


def _ensemble(core, cfg):
    lum, ref = [], []
    for s in range(SEED, SEED + N_SEEDS):
        l, r = _run(core, cfg, s)
        lum.append(l); ref.append(r)
    return np.mean(np.vstack(lum), axis=0), np.mean(np.vstack(ref), axis=0)


def main() -> int:
    run_id = uuid.uuid4().hex
    try:
        core = build_core()
        lum_w, ref_w = _ensemble(core, REFUGE)      # with crypt refugium
        lum_c, ref_c = _ensemble(core, CONTROL)     # no refuge (control)
        t = np.arange(len(lum_w))

        base_w = float(np.mean(lum_w[BASE[0]:BASE[1]]))
        base_c = float(np.mean(lum_c[BASE[0]:BASE[1]]))
        pulse_min_w = float(np.min(lum_w[PULSE[0]:PULSE[1]]))
        pulse_min_c = float(np.min(lum_c[PULSE[0]:PULSE[1]]))
        refugium_pulse_min_w = float(np.min(ref_w[PULSE[0]:PULSE[1]]))
        refugium_pulse_min_c = float(np.min(ref_c[PULSE[0]:PULSE[1]]))
        baseline_lift = base_w / base_c if base_c > 0 else float("nan")
        resistance_ratio = pulse_min_w / pulse_min_c if pulse_min_c > 0 else float("nan")

        viz_dir = STUDY_DIR / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)
        viz.write_html(rviz.refugium_timeseries(t, lum_w, ref_w, pulse=PULSE),
                       viz_dir / "refugium_timeseries.html")
        viz.write_html(rviz.resilience_comparison(t, lum_w, lum_c, pulse=PULSE),
                       viz_dir / "resilience_comparison.html")
        viz_paths = [viz_dir / "refugium_timeseries.html", viz_dir / "resilience_comparison.html"]

        t_res = resistance_ratio >= RESISTANCE_RATIO_MIN
        t_lift = baseline_lift >= BASELINE_LIFT_MIN
        outcomes = {
            "baseline_lift": round(baseline_lift, 3),
            "resistance_ratio": round(resistance_ratio, 3),
            "lumen_baseline_with": round(base_w, 2),
            "lumen_baseline_without": round(base_c, 2),
            "lumen_pulse_min_with": round(pulse_min_w, 2),
            "lumen_pulse_min_without": round(pulse_min_c, 2),
            "refugium_pulse_min_with": round(refugium_pulse_min_w, 2),
            "refugium_pulse_min_without": round(refugium_pulse_min_c, 2),
            "refugium-confers-resistance": "PASS" if t_res else "FAIL",
            "refugium-lifts-baseline": "PASS" if t_lift else "FAIL",
        }
        print("=== gut-mucosal-refugia verdicts ===")
        print(f"  lumen baseline  with refuge = {base_w:.1f}   without = {base_c:.1f}   lift = {baseline_lift:.2f}")
        print(f"  lumen pulse-trough  with = {pulse_min_w:.1f}   without = {pulse_min_c:.1f}   resistance = {resistance_ratio:.2f}")
        print(f"  refugium holds through pulse  with = {refugium_pulse_min_w:.1f}   control = {refugium_pulse_min_c:.1f}")
    except Exception:
        raise

    if mirror_viz_dir is not None:
        try:
            mirror_viz_dir(WORKSPACE_ROOT, run_id, viz_paths)
        except Exception:
            pass
    if append_run_history is not None:
        try:
            append_run_history(STUDY_DIR, {
                "run_id": run_id, "status": "completed", "canonical": True,
                "spec_id": SPEC_ID, "n_steps": STEPS, "emitter": "ram",
                "completed_at": time.time(), "outcomes": outcomes})
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
