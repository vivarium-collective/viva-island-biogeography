#!/usr/bin/env python3
"""Canonical run for the ``gut-washout`` study.

Does peristaltic washout set luminal richness and zone metabolic function along
the gut? The lumen is a flow reactor (chemostat) swept distally at a dilution
rate ``D ~ 1/transit_time``; a taxon is retained only while it out-grows the
flow (survival iff ``mu_i > D``; Cremer et al. 2017). This run sweeps ``D`` across
gut positions (the longitudinal transit gradient) with immigration held fixed and
measures:

* the **washout cliff** — equilibrium luminal richness S*(D) collapsing once ``D``
  crosses the growth-rate distribution: the species-RETENTION law that replaces
  the species-area law (``cliff_ratio`` = richness at fast flow / richness at slow
  flow, expected far below 1); and
* the **flow → metabolic-function zonation** — the fast-growing simple-sugar
  fermenter guild enriched at fast flow while the slow-growing fiber-fermenting
  SCFA guild is retained only at slow flow (Tropini et al. 2017): ``guild_gain`` =
  simple-sugar fraction in the growth-selective band minus at slow flow.

Run from the workspace root::

    python workspace/studies/gut-washout/sims/run.py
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
from viva_island_biogeography.composites.washout import build_washout_document
from viva_island_biogeography.composites import washout as wviz
from viva_island_biogeography import viz

try:  # run-history ledger moved across workbench versions; record if present
    from vivarium_workbench.lib.run_history_ledger import append_run_history
except Exception:  # pragma: no cover
    append_run_history = None
try:
    from vivarium_workbench.lib.run_viz import mirror_viz_dir
except Exception:  # pragma: no cover
    mirror_viz_dir = None

SPEC_ID = "viva_island_biogeography.composites.washout.washout_island"
STUDY_SLUG = "gut-washout"
INVESTIGATION_SLUG = "island-biogeography"

# One shared transit gradient (D from slow distal colon to fast proximal gut),
# a fixed immigration stream, and the taxon growth-rate pool held across islands.
N_ISLANDS = 24
N_POOL = 80
DILUTION_MIN = 0.0
DILUTION_MAX = 0.8
MU_MEAN = 0.30
MU_SD = 0.10
GUILD_THRESHOLD = 0.30
STEPS = 400
SEED = 1
N_SEEDS = 6
TAIL_FRAC = 0.25

# Bands (in dilution-rate units) used to read the cliff + the guild shift.
LOW_D_MAX = 0.10          # slow distal colon: full retention (pool mix)
HIGH_D_MIN = 0.60         # fast proximal gut: deep washout
SELECTIVE_LO, SELECTIVE_HI = 0.25, 0.45  # growth-selective band around mu_mean

# Outcome gates
CLIFF_RATIO_MAX = 0.20    # richness(fast flow)/richness(slow flow) must collapse >= 80%


def _run(core, *, seed):
    doc = build_washout_document(
        n_islands=N_ISLANDS, n_pool=N_POOL,
        dilution_min=DILUTION_MIN, dilution_max=DILUTION_MAX,
        colonization_base=0.1, persist_extinction=0.02, washout_extinction=0.8,
        mu_mean=MU_MEAN, mu_sd=MU_SD, mu_min=0.05, mu_max=0.60,
        guild_threshold=GUILD_THRESHOLD, pool_seed=12345, seed=seed)
    sim = Composite({"state": doc}, core=core)
    sim.run(float(STEPS))
    return gather_emitter_results(sim)[("emitter",)]


def _tail_mean(rows, names, key):
    t = rows[max(0, int(len(rows) * (1 - TAIL_FRAC))):]
    return np.array([float(np.mean([r[key][n] for r in t])) for n in names])


def main() -> int:
    run_id = uuid.uuid4().hex
    try:
        core = build_core()
        names = [f"gut_{i:02d}" for i in range(N_ISLANDS)]

        rows0 = _run(core, seed=SEED)
        D = np.array([rows0[-1]["island_meta"][n]["dilution_rate"] for n in names])

        S_ens, simp_ens, fib_ens = [], [], []
        for s in range(SEED, SEED + N_SEEDS):
            rows = rows0 if s == SEED else _run(core, seed=s)
            S_ens.append(_tail_mean(rows, names, "richness"))
            simp_ens.append(_tail_mean(rows, names, "simple_richness"))
            fib_ens.append(_tail_mean(rows, names, "fiber_richness"))
        S = np.mean(np.vstack(S_ens), axis=0)
        simple = np.mean(np.vstack(simp_ens), axis=0)
        fiber = np.mean(np.vstack(fib_ens), axis=0)

        # --- derived scalars ---------------------------------------------
        S_low = float(np.mean(S[D < LOW_D_MAX]))
        S_high = float(np.mean(S[D > HIGH_D_MIN]))
        cliff_ratio = S_high / S_low if S_low > 0 else float("nan")

        frac = np.divide(simple, S, out=np.zeros_like(simple), where=S > 0)
        sel = (D >= SELECTIVE_LO) & (D <= SELECTIVE_HI)
        frac_low = float(np.mean(frac[D < LOW_D_MAX]))
        frac_sel = float(np.mean(frac[sel]))
        guild_gain = frac_sel - frac_low

        # --- figures ------------------------------------------------------
        viz_dir = STUDY_DIR / "viz"
        viz_dir.mkdir(parents=True, exist_ok=True)
        viz.write_html(wviz.washout_cliff(D, S, mu_mean=MU_MEAN),
                       viz_dir / "washout_cliff.html")
        viz.write_html(wviz.guild_zonation(D, simple, fiber),
                       viz_dir / "guild_zonation.html")
        viz_paths = [viz_dir / "washout_cliff.html", viz_dir / "guild_zonation.html"]

        # --- gates --------------------------------------------------------
        t_cliff = cliff_ratio <= CLIFF_RATIO_MAX
        t_guild = guild_gain > 0.0
        outcomes = {
            "cliff_ratio": round(cliff_ratio, 4),
            "richness_slow_flow": round(S_low, 2),
            "richness_fast_flow": round(S_high, 2),
            "simple_frac_slow_flow": round(frac_low, 3),
            "simple_frac_selective": round(frac_sel, 3),
            "guild_gain": round(guild_gain, 3),
            "washout-cliff": "PASS" if t_cliff else "FAIL",
            "flow-guild-zonation": "PASS" if t_guild else "FAIL",
        }
        print("=== gut-washout verdicts ===")
        print(f"  richness  slow flow (D<{LOW_D_MAX}) = {S_low:.1f}   "
              f"fast flow (D>{HIGH_D_MIN}) = {S_high:.1f}")
        print(f"  cliff_ratio = {cliff_ratio:.4f}  (<= {CLIFF_RATIO_MAX}? {t_cliff})")
        print(f"  simple-sugar fraction  slow flow = {frac_low:.3f}  "
              f"selective band = {frac_sel:.3f}  gain = {guild_gain:+.3f}  (> 0? {t_guild})")
        print("  S*(D):", np.round(S, 1).tolist())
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
