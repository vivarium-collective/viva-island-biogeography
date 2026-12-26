#!/usr/bin/env python3
"""Canonical run for the ``gut-refugium-resilience-threshold`` study.

Where, in refuge-protection x crypt-exchange space, does a crypt refugium actually
rescue the lumen? The companion study (gut-mucosal-refugia) fixed one protective
refuge and one non-protective control; this study SWEEPS the two knobs that define
a refuge — ``refugium_extinction`` (how well the crypt shelters taxa from a
perturbation) and ``reseed_rate`` (how fast the crypt reseeds the lumen) — and maps
the resilience phase boundary: the critical protection + exchange above which the
lumen stays seeded through a washout/antibiotic pulse and below which it collapses.

Decision view: a persisted (reseed_rate x refugium_extinction) grid coloured by the
lumen richness at the pulse trough, with the PASS/FAIL boundary drawn at a floor
set relative to the no-refuge corner. This connects SPATIAL structure (a sheltered,
reseeding compartment) to FUNCTION (resistance to a perturbation) as a located
threshold, not a single run.

Run from the workspace root::

    python workspace/studies/gut-refugium-resilience-threshold/sims/run.py
"""
from __future__ import annotations

import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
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

SPEC_ID = "viva_island_biogeography.composites.refugium.refugium_rescue"
STUDY_SLUG = "gut-refugium-resilience-threshold"
INVESTIGATION_SLUG = "island-biogeography"

STEPS = 300
PULSE = (150, 180)
N_SEEDS = 4
SEED0 = 1

# The two knobs that define a refuge, swept into a phase map.
EREF_VALS = [0.02, 0.05, 0.10, 0.20, 0.40, 0.80]   # refugium_extinction (low = protective)
RESEED_VALS = [0.0, 0.05, 0.10, 0.20, 0.40]        # crypt<->lumen reseed rate
FLOOR_FACTOR = 1.5   # a cell is resilient if lumen trough >= 1.5x the no-refuge corner

# Acceptance gates (pre-registered)
PASS_FRACTION_LO = 0.0   # both regions must exist: strictly > 0 and < 1
PASS_FRACTION_HI = 1.0


def _cell(core, e_ref, reseed):
    """Ensemble-mean lumen & refugium richness series for one grid cell."""
    lum, ref = [], []
    for s in range(SEED0, SEED0 + N_SEEDS):
        doc = build_refugium_document(
            pulse_start=PULSE[0], pulse_end=PULSE[1], seed=s,
            refugium_extinction=e_ref, reseed_rate=reseed)
        sim = Composite({"state": doc}, core=core)
        sim.run(float(STEPS))
        rows = gather_emitter_results(sim)[("emitter",)]
        lum.append([r["lumen_richness"] for r in rows])
        ref.append([r["refugium_richness"] for r in rows])
    lum = np.mean(np.array(lum, dtype=float), axis=0)
    ref = np.mean(np.array(ref, dtype=float), axis=0)
    base = float(np.mean(lum[100:149]))
    lpm = float(np.min(lum[PULSE[0]:PULSE[1]]))
    rpm = float(np.min(ref[PULSE[0]:PULSE[1]]))
    return base, lpm, rpm


def _spearman(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    if np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    run_id = uuid.uuid4().hex
    core = build_core()

    ne, nr = len(EREF_VALS), len(RESEED_VALS)
    lpm = np.zeros((ne, nr)); base = np.zeros((ne, nr)); rpm = np.zeros((ne, nr))
    records = []
    for i, e_ref in enumerate(EREF_VALS):
        for j, reseed in enumerate(RESEED_VALS):
            b, l, r = _cell(core, e_ref, reseed)
            base[i, j], lpm[i, j], rpm[i, j] = b, l, r
            records.append({"refugium_extinction": e_ref, "reseed_rate": reseed,
                            "lumen_baseline": round(b, 2), "lumen_pulse_min": round(l, 2),
                            "refugium_pulse_min": round(r, 2)})

    # Resilience floor from the no-refuge corner (max e_ref, zero reseed).
    corner = lpm[EREF_VALS.index(max(EREF_VALS)), RESEED_VALS.index(0.0)]
    floor = FLOOR_FACTOR * corner
    resilient = lpm >= floor
    for rec in records:
        rec["resilient"] = bool(rec["lumen_pulse_min"] >= floor)
    pass_fraction = float(resilient.mean())

    # Locate the threshold on the most-protective crypt row (min e_ref): resilience
    # should rise with reseed_rate, and cross the floor at a critical reseed value.
    prot = lpm[0, :]                       # EREF_VALS[0] is the smallest (most protective)
    reseed_corr = _spearman(RESEED_VALS, prot)
    crossing = [RESEED_VALS[j] for j in range(nr) if prot[j] >= floor]
    threshold_reseed = float(min(crossing)) if crossing else float("nan")

    # Persist the grid artifact.
    grid_dir = STUDY_DIR / "grid"; grid_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    try:
        df.to_parquet(grid_dir / "phase_map.parquet", index=False)
        grid_path = grid_dir / "phase_map.parquet"
    except Exception:
        df.to_csv(grid_dir / "phase_map.csv", index=False)
        grid_path = grid_dir / "phase_map.csv"

    # Decision figure.
    viz_dir = STUDY_DIR / "viz"; viz_dir.mkdir(parents=True, exist_ok=True)
    viz.write_html(rviz.resilience_phase_map(RESEED_VALS, EREF_VALS, lpm, floor),
                   viz_dir / "resilience_phase_map.html")

    both_regions = PASS_FRACTION_LO < pass_fraction < PASS_FRACTION_HI
    rises = reseed_corr > 0
    outcomes = {
        "pass_fraction": round(pass_fraction, 3),
        "resilience_floor": round(floor, 2),
        "no_refuge_corner_trough": round(float(corner), 2),
        "threshold_reseed_at_protective_crypt": threshold_reseed,
        "reseed_resilience_corr": round(reseed_corr, 3),
        "n_cells": ne * nr,
        "phase-map-has-both-regions": "PASS" if both_regions else "FAIL",
        "threshold-rises-with-reseed": "PASS" if rises else "FAIL",
    }
    print("=== gut-refugium-resilience-threshold verdicts ===")
    print(f"  grid {ne}x{nr} ({ne*nr} cells), {N_SEEDS} seeds; resilience floor = {floor:.1f} taxa (1.5x no-refuge corner {corner:.1f})")
    print(f"  pass_fraction = {pass_fraction:.2f}  (both regions: {both_regions})")
    print(f"  at the protective crypt (e_ref={EREF_VALS[0]}): resilience rises with reseed (Spearman {reseed_corr:.2f}); threshold reseed = {threshold_reseed}")
    print(f"  grid -> {grid_path}")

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
