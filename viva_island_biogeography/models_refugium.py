"""Mucosal / crypt refugium — a two-compartment rescue against washout.

A fifth island process for Layer 4 (the gut), building directly on the lumen
washout model (:mod:`.models_washout`). Tropini et al. (2017, tropini2017gut) and
Lee et al. (2013, lee2013bacterial) describe crypts and the inner mucus layer as
low-flow spatial refugia: they shelter taxa from the peristaltic washout that
sweeps the lumen, and after an antibiotic or flow perturbation the crypt-resident
microbes RESEED the lumen — conferring colonization resistance. This is the
Brown & Kodric-Brown (1977) rescue effect given a spatial, gut-specific form.

The process models ONE gut site as two coupled compartments per taxon:

* **lumen** — high-flow; a taxon is retained only while it out-grows the dilution
  rate (survival iff ``mu_i > D``; washout extinction, exactly as the lumen model);
* **refugium** (crypt + inner mucus) — low-flow; a sheltered, low extinction rate
  ``refugium_extinction`` that a perturbation barely touches.

Coupling: fixed immigration seeds the refugium; each generation a refugium-resident
taxon reseeds the lumen with probability ``reseed_rate`` (crypt -> lumen), and a
lumen taxon seeds the refugium with probability ``reseed_rate`` (lumen -> crypt).
A taxon is present in the SYSTEM if present in either compartment.

To read resilience, a **washout pulse** (an antibiotic / flow perturbation) spikes
the lumen dilution to ``pulse_dilution`` over ``[pulse_start, pulse_end)`` ticks,
clearing the lumen. With a protective refugium (low ``refugium_extinction``,
``reseed_rate`` > 0) the crypt survives the pulse and reseeds the lumen afterwards
(recovery = colonization resistance); with no refuge (high ``refugium_extinction``
and/or ``reseed_rate`` = 0) the lumen stays collapsed. The gap between the two is
the resilience the refugium buys — the honest, emergent result.
"""

from __future__ import annotations

import random

from process_bigraph import Process

from .models_washout import taxon_growth_rates


class MucosalRefugiumProcess(Process):
    """One gut site as coupled lumen + crypt/mucus refugium under a washout pulse.

    Outputs (deltas, so the float stores accumulate to absolute values — the
    workspace's mass/length delta precedent):

    lumen_richness, refugium_richness, system_richness : float
        Per-tick richness deltas for the lumen, the refugium, and the union; the
        stores accumulate to the absolute counts, so the emitter frames give the
        richness time series through the pulse and its recovery.
    """

    config_schema = {
        "name": {"_type": "string", "_default": "gut_site"},
        "n_pool": {"_type": "integer", "_default": 80},
        "dilution_rate": {"_type": "float", "_default": 0.45},
        "pulse_dilution": {"_type": "float", "_default": 5.0},
        "pulse_start": {"_type": "integer", "_default": 150},
        "pulse_end": {"_type": "integer", "_default": 180},
        "colonization_base": {"_type": "float", "_default": 0.1},
        "persist_extinction": {"_type": "float", "_default": 0.02},
        "washout_extinction": {"_type": "float", "_default": 0.8},
        "refugium_extinction": {"_type": "float", "_default": 0.02},
        "reseed_rate": {"_type": "float", "_default": 0.25},
        "mu_mean": {"_type": "float", "_default": 0.30},
        "mu_sd": {"_type": "float", "_default": 0.10},
        "mu_min": {"_type": "float", "_default": 0.05},
        "mu_max": {"_type": "float", "_default": 0.60},
        "pool_seed": {"_type": "integer", "_default": 12345},
        "seed": {"_type": "integer", "_default": 0},
    }

    def __init__(self, config=None, core=None):
        super().__init__(config=config, core=core)
        self.n = int(self.config["n_pool"])
        self.species = [f"Taxon_{i}" for i in range(self.n)]
        self.mu = taxon_growth_rates(
            self.n, self.config["mu_mean"], self.config["mu_sd"],
            self.config["mu_min"], self.config["mu_max"], self.config["pool_seed"])
        self.c = float(self.config["colonization_base"])
        self.persist = float(self.config["persist_extinction"])
        self.washout = float(self.config["washout_extinction"])
        self.e_ref = float(self.config["refugium_extinction"])
        self.reseed = float(self.config["reseed_rate"])
        self.D = float(self.config["dilution_rate"])
        self.pulse_D = float(self.config["pulse_dilution"])
        self.p0 = int(self.config["pulse_start"])
        self.p1 = int(self.config["pulse_end"])
        self._rng = random.Random((self.config["seed"], self.config["name"]).__hash__())
        self._tick = 0
        # Occupancy owned INSIDE the process (the two compartments are internal
        # sub-habitats of one site; only the richness readouts are published).
        self.lum = [False] * self.n
        self.ref = [False] * self.n
        self._pl = self._pr = self._ps = 0

    def inputs(self):
        return {}

    def outputs(self):
        return {
            "lumen_richness": "float",
            "refugium_richness": "float",
            "system_richness": "float",
        }

    def update(self, state, interval):
        t = self._tick
        self._tick += 1
        in_pulse = self.p0 <= t < self.p1
        D_t = self.pulse_D if in_pulse else self.D
        rng = self._rng.random

        for i in range(self.n):
            mu_i = self.mu[i]
            # --- refugium: low, flow-sheltered extinction + fixed immigration ---
            if self.ref[i]:
                if rng() < self.e_ref:
                    self.ref[i] = False
            else:
                if rng() < self.c:
                    self.ref[i] = True
            # --- lumen: washout extinction (survival iff mu_i > D_t) ---
            e_lum = self.washout if D_t >= mu_i else self.persist
            if self.lum[i]:
                if rng() < e_lum:
                    self.lum[i] = False
            else:
                # reseed from the refugium (crypt -> lumen), else small direct immigration
                if self.ref[i] and rng() < self.reseed:
                    self.lum[i] = True
                elif rng() < self.c:
                    self.lum[i] = True
            # --- lumen -> refugium seeding (a luminal taxon can enter the crypt) ---
            if self.lum[i] and not self.ref[i] and rng() < self.reseed:
                self.ref[i] = True

        lum_now = sum(self.lum)
        ref_now = sum(self.ref)
        sys_now = sum(1 for i in range(self.n) if self.lum[i] or self.ref[i])
        d_l = float(lum_now - self._pl); self._pl = lum_now
        d_r = float(ref_now - self._pr); self._pr = ref_now
        d_s = float(sys_now - self._ps); self._ps = sys_now
        return {"lumen_richness": d_l, "refugium_richness": d_r, "system_richness": d_s}
