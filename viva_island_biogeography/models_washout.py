"""Flow-reactor (chemostat) washout extinction — the gut-lumen island process.

A fourth island model alongside the MacArthur-Wilson, neutral, general-dynamic
and rescue-effect processes. Where :class:`MacArthurWilsonEquilibriumProcess`
sets extinction by island **area**, this sets it by **flow**: the gut lumen is a
well-mixed flow reactor whose contents are swept distally by peristalsis at a
dilution rate ``D ~ 1 / transit_time``. Each taxon in the mainland pool carries a
maximum growth rate ``mu_i``; a taxon can only hold its ground while it out-grows
the flow, so **survival iff mu_i > D** (Cremer et al. 2017, *PNAS* — effect of
flow on the gut microbiota; washout threshold where growth balances dilution).

This turns the species-**area** law of the MacArthur-Wilson model into a
species-**retention** law with a washout cliff: as ``D`` rises past the growth-rate
distribution, taxa drop out sharply rather than smoothly. Connecting SPATIAL
organization to FUNCTION (Tropini et al. 2017): along the gut's longitudinal
transit gradient, fast proximal flow (high ``D``) retains only the fastest growers
— simple-sugar-fermenting facultative anaerobes — while slow distal flow (low
``D``) also retains the slow-growing fiber-fermenting SCFA producers. The guild
split is read out directly, so one run shows metabolic function zoned by flow.

Model (parallel to :class:`MacArthurWilsonEquilibriumProcess`, present/absent
occupancy with FIXED immigration so the only thing that varies is washout):

* mainland pool of ``n_pool`` taxa; taxon ``i`` has a growth rate ``mu_i`` drawn
  once from ``pool_seed`` (a POOL property — identical across every island, so
  richness-vs-``D`` across islands is a clean retention gradient);
* immigration is held fixed: each absent taxon colonizes with probability
  ``colonization_base`` regardless of ``D`` (the filler's "immigration held
  fixed");
* washout extinction: a present taxon goes extinct per generation with
  probability ``washout_extinction`` when ``D >= mu_i`` (it cannot out-grow the
  flow) and only ``persist_extinction`` when ``D < mu_i`` (baseline turnover).

Equilibrium occupancy of taxon ``i`` is therefore ``c / (c + e_i)`` — near
``c/(c+persist)`` when it out-grows the flow and near ``c/(c+washout)`` when it
is washed out — so equilibrium richness ``S*(D) = sum_i c/(c+e_i)`` collapses as
``D`` sweeps across the growth-rate distribution. No empirical numbers are fitted
here: ``mu`` range, ``D`` range and the two extinction rates are exposed tunables.
"""

from __future__ import annotations

import random

import numpy as np
from process_bigraph import Process


def taxon_growth_rates(n_pool: int, mu_mean: float, mu_sd: float,
                       mu_min: float, mu_max: float, pool_seed: int) -> list[float]:
    """Per-taxon maximum growth rates ``mu_i`` — a reproducible POOL property.

    Drawn once from ``pool_seed`` as a normal ``N(mu_mean, mu_sd)`` clipped to
    ``[mu_min, mu_max]`` and sorted ascending, so taxon index runs slow- to
    fast-growing. Identical for every island (not keyed by island), which is what
    makes richness-vs-``D`` across islands a clean species-retention gradient.
    """
    rng = np.random.default_rng(pool_seed)
    mu = rng.normal(mu_mean, mu_sd, size=n_pool)
    mu = np.clip(mu, mu_min, mu_max)
    mu.sort()
    return [float(x) for x in mu]


class WashoutIslandProcess(Process):
    """One gut location as a flow reactor under peristaltic washout.

    One ``update`` == one generation (discrete; keep ``interval`` 1.0). A mainland
    pool of ``n_pool`` taxa feeds the location; each taxon is present (1) or
    absent (0). Immigration is fixed; extinction is set by whether the taxon
    out-grows the local dilution rate ``D`` (``survival iff mu_i > D``).

    Outputs (all deltas, so the stores accumulate to absolute values — the
    workspace's mass/length delta precedent):

    presence : map[string, float]
        Per-taxon occupancy delta (+1 colonization, -1 washout/turnover).
    richness : float
        Local richness delta; accumulates to the present-taxon count.
    cum_washouts : float
        Per-tick gross washout+turnover extinction events (delta -> running total).
    simple_richness, fiber_richness : float
        Richness deltas for the two metabolic guilds — taxa with ``mu_i`` at or
        above ``guild_threshold`` are simple-sugar fermenters (fast growers), the
        rest are fiber-fermenting SCFA producers (slow growers). Their ratio vs
        ``D`` is the flow -> metabolic-function zonation.
    """

    config_schema = {
        "name": {"_type": "string", "_default": "lumen"},
        "n_pool": {"_type": "integer", "_default": 80},
        "dilution_rate": {"_type": "float", "_default": 0.1},
        "colonization_base": {"_type": "float", "_default": 0.1},
        "persist_extinction": {"_type": "float", "_default": 0.02},
        "washout_extinction": {"_type": "float", "_default": 0.8},
        "mu_mean": {"_type": "float", "_default": 0.30},
        "mu_sd": {"_type": "float", "_default": 0.10},
        "mu_min": {"_type": "float", "_default": 0.05},
        "mu_max": {"_type": "float", "_default": 0.60},
        "guild_threshold": {"_type": "float", "_default": 0.30},
        "pool_seed": {"_type": "integer", "_default": 12345},
        "seed": {"_type": "integer", "_default": 0},
    }

    def __init__(self, config=None, core=None):
        super().__init__(config=config, core=core)
        self.n_pool = int(self.config["n_pool"])
        self.species_list = [f"Taxon_{i}" for i in range(self.n_pool)]
        self.mu = taxon_growth_rates(
            self.n_pool, self.config["mu_mean"], self.config["mu_sd"],
            self.config["mu_min"], self.config["mu_max"], self.config["pool_seed"])
        self.D = float(self.config["dilution_rate"])
        self.c = float(self.config["colonization_base"])
        threshold = float(self.config["guild_threshold"])
        # Per-taxon washout extinction: high when the flow out-paces growth.
        washout = float(self.config["washout_extinction"])
        persist = float(self.config["persist_extinction"])
        self.e = [washout if self.D >= mu_i else persist for mu_i in self.mu]
        self.is_simple = [mu_i >= threshold for mu_i in self.mu]  # fast growers
        self._rng = random.Random((self.config["seed"], self.config["name"]).__hash__())
        self._prev_richness = 0
        self._prev_simple = 0
        self._prev_fiber = 0

    def inputs(self):
        return {"presence": "map[string,float]"}

    def outputs(self):
        return {
            "presence": "map[string,float]",
            "richness": "float",
            "cum_washouts": "float",
            "simple_richness": "float",
            "fiber_richness": "float",
        }

    def initial_state(self):
        return {"presence": {s: 0.0 for s in self.species_list}}

    def update(self, state, interval):
        presence = dict(state.get("presence", {}) or {})
        delta: dict[str, float] = {}
        washouts = 0
        for i, s in enumerate(self.species_list):
            present = float(presence.get(s, 0.0)) > 0.0
            if present:
                if self._rng.random() < self.e[i]:  # washout or baseline turnover
                    delta[s] = -1.0
                    washouts += 1
            else:
                if self._rng.random() < self.c:  # fixed immigration
                    delta[s] = 1.0

        present_now = [
            float(presence.get(s, 0.0)) + delta.get(s, 0.0) > 0.0
            for s in self.species_list
        ]
        richness_now = sum(present_now)
        simple_now = sum(1 for i in range(self.n_pool) if present_now[i] and self.is_simple[i])
        fiber_now = richness_now - simple_now

        d_richness = float(richness_now - self._prev_richness)
        d_simple = float(simple_now - self._prev_simple)
        d_fiber = float(fiber_now - self._prev_fiber)
        self._prev_richness = richness_now
        self._prev_simple = simple_now
        self._prev_fiber = fiber_now

        return {
            "presence": delta,
            "richness": d_richness,
            "cum_washouts": float(washouts),
            "simple_richness": d_simple,
            "fiber_richness": d_fiber,
        }
