"""Composite generator: the gut lumen as a chemostat archipelago under washout.

Independent "islands" are gut longitudinal positions, each a
:class:`WashoutIslandProcess` drawing from one shared mainland taxa pool but
sitting at its own dilution rate ``D ~ 1/transit_time``. The islands span a
(linear-spaced) gradient of ``D`` from slow distal colon (low ``D``) to fast
proximal small intestine (high ``D``), so one run yields:

* the **washout cliff** — equilibrium luminal richness S*(D) collapsing as ``D``
  crosses the growth-rate distribution (survival iff ``mu_i > D``; Cremer 2017),
  the species-**retention** law that replaces the species-area law; and
* the **flow -> metabolic-function zonation** — the simple-sugar-fermenter guild
  (fast growers) fraction rising with ``D`` while the fiber-fermenting SCFA guild
  (slow growers) is retained only at low ``D`` (Tropini 2017).

Unlike :func:`island_archipelago` there is no inter-island migration coupler:
each gut position is an independent flow reactor fed by a fixed immigration
stream, exactly as the MacArthur-Wilson equilibrium archipelago treats its
islands as independent draws from the mainland. Washout, not area, sets which
taxa are retained.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from process_bigraph.composite_generator import composite_generator

from ..core import register_processes
from ..types import register_types
from ..viz import CATEGORICAL, MUTED, SURFACE, _apply_theme, write_html  # noqa: F401


def _lin_space(lo: float, hi: float, n: int) -> list[float]:
    if n <= 1:
        return [hi] * max(1, n)
    return list(np.linspace(lo, hi, n))


def build_washout_document(
    *,
    n_islands: int,
    n_pool: int,
    dilution_min: float,
    dilution_max: float,
    colonization_base: float,
    persist_extinction: float,
    washout_extinction: float,
    mu_mean: float,
    mu_sd: float,
    mu_min: float,
    mu_max: float,
    guild_threshold: float,
    pool_seed: int = 12345,
    interval: float = 1.0,
    seed: int = 0,
):
    """Assemble the process-bigraph document for a gut-washout archipelago."""
    dilutions = _lin_space(dilution_min, dilution_max, n_islands)
    species_list = [f"Taxon_{i}" for i in range(n_pool)]

    presence_store: dict[str, dict] = {}
    richness_store: dict[str, float] = {}
    washouts_store: dict[str, float] = {}
    simple_store: dict[str, float] = {}
    fiber_store: dict[str, float] = {}
    island_meta: dict[str, dict] = {}
    nodes: dict[str, dict] = {}

    for idx in range(n_islands):
        name = f"gut_{idx:02d}"
        D = float(dilutions[idx])
        transit = float(1.0 / D) if D > 0 else 0.0  # 0 == "no flow" sentinel
        # Lay positions along a line (the longitudinal axis): x = dilution rank.
        x = float(idx)
        y = 0.0

        presence_store[name] = {s: 0.0 for s in species_list}
        richness_store[name] = 0.0
        washouts_store[name] = 0.0
        simple_store[name] = 0.0
        fiber_store[name] = 0.0
        island_meta[name] = {"dilution_rate": D, "transit_time": transit, "x": x, "y": y}

        nodes[name] = {
            "_type": "process",
            "address": "local:WashoutIslandProcess",
            "config": {
                "name": name,
                "n_pool": n_pool,
                "dilution_rate": D,
                "colonization_base": colonization_base,
                "persist_extinction": persist_extinction,
                "washout_extinction": washout_extinction,
                "mu_mean": mu_mean,
                "mu_sd": mu_sd,
                "mu_min": mu_min,
                "mu_max": mu_max,
                "guild_threshold": guild_threshold,
                "pool_seed": pool_seed,
                "seed": seed + idx,
            },
            "interval": interval,
            "inputs": {"presence": ["presence", name]},
            "outputs": {
                "presence": ["presence", name],
                "richness": ["richness", name],
                "cum_washouts": ["washouts", name],
                "simple_richness": ["simple_richness", name],
                "fiber_richness": ["fiber_richness", name],
            },
        }

    document = {
        "presence": presence_store,
        "richness": richness_store,
        "washouts": washouts_store,
        "simple_richness": simple_store,
        "fiber_richness": fiber_store,
        "island_meta": island_meta,
        **nodes,
        "emitter": {
            "_type": "step",
            "address": "local:RAMEmitter",
            "config": {
                "emit": {
                    "richness": "map[string,float]",
                    "washouts": "map[string,float]",
                    "simple_richness": "map[string,float]",
                    "fiber_richness": "map[string,float]",
                    "presence": "map[string,map[string,float]]",
                    "island_meta": "map[string,map[string,float]]",
                    "time": "float",
                }
            },
            "inputs": {
                "richness": ["richness"],
                "washouts": ["washouts"],
                "simple_richness": ["simple_richness"],
                "fiber_richness": ["fiber_richness"],
                "presence": ["presence"],
                "island_meta": ["island_meta"],
                "time": ["global_time"],
            },
        },
    }
    return document


@composite_generator(
    name="washout_island",
    description=(
        "The gut lumen as a chemostat archipelago: independent gut positions "
        "spanning a dilution-rate (1/transit) gradient, each a flow reactor where "
        "a taxon is retained only while it out-grows the flow (survival iff "
        "mu_i > D; Cremer 2017). One run yields the washout cliff (species-"
        "retention law) and the flow -> metabolic-guild zonation (Tropini 2017). "
        "Immigration is held fixed; washout, not area, sets extinction."
    ),
    parameters={
        "n_islands": {"type": "integer", "default": 24,
                      "description": "Number of gut positions along the longitudinal axis"},
        "n_pool": {"type": "integer", "default": 80,
                   "description": "Mainland taxa-pool size P"},
        "dilution_min": {"type": "float", "default": 0.0,
                         "description": "Lowest dilution rate D (slow distal colon)"},
        "dilution_max": {"type": "float", "default": 0.8,
                         "description": "Highest dilution rate D (fast proximal small intestine)"},
        "colonization_base": {"type": "float", "default": 0.1,
                              "description": "Fixed per-taxon immigration probability (independent of D)"},
        "persist_extinction": {"type": "float", "default": 0.02,
                               "description": "Baseline turnover extinction when the taxon out-grows the flow"},
        "washout_extinction": {"type": "float", "default": 0.8,
                               "description": "Extinction per generation when D >= mu_i (washed out)"},
        "mu_mean": {"type": "float", "default": 0.30,
                    "description": "Mean taxon max growth rate (pool draw)"},
        "mu_sd": {"type": "float", "default": 0.10,
                  "description": "SD of taxon max growth rates; smaller -> sharper cliff"},
        "mu_min": {"type": "float", "default": 0.05,
                   "description": "Min growth rate (clip)"},
        "mu_max": {"type": "float", "default": 0.60,
                   "description": "Max growth rate (clip)"},
        "guild_threshold": {"type": "float", "default": 0.30,
                            "description": "mu at/above -> simple-sugar fermenter (fast); below -> fiber/SCFA (slow)"},
        "pool_seed": {"type": "integer", "default": 12345,
                      "description": "Seed for the taxon growth-rate pool (shared across islands)"},
        "interval": {"type": "float", "default": 1.0,
                     "description": "Generations per tick (discrete model: keep 1.0)"},
        "seed": {"type": "integer", "default": 0,
                 "description": "RNG seed; each island uses seed + its index"},
    },
    emitters=[{
        "address": "local:ParquetEmitter",
        "paths": ["richness", "washouts", "simple_richness", "fiber_richness",
                  "presence", "island_meta"],
    }],
    core_extensions=[register_types, register_processes],
)
def washout_island(
    core=None,
    *,
    n_islands=24,
    n_pool=80,
    dilution_min=0.0,
    dilution_max=0.8,
    colonization_base=0.1,
    persist_extinction=0.02,
    washout_extinction=0.8,
    mu_mean=0.30,
    mu_sd=0.10,
    mu_min=0.05,
    mu_max=0.60,
    guild_threshold=0.30,
    pool_seed=12345,
    interval=1.0,
    seed=0,
):
    return build_washout_document(
        n_islands=n_islands,
        n_pool=n_pool,
        dilution_min=dilution_min,
        dilution_max=dilution_max,
        colonization_base=colonization_base,
        persist_extinction=persist_extinction,
        washout_extinction=washout_extinction,
        mu_mean=mu_mean,
        mu_sd=mu_sd,
        mu_min=mu_min,
        mu_max=mu_max,
        guild_threshold=guild_threshold,
        pool_seed=pool_seed,
        interval=interval,
        seed=seed,
    )


# --------------------------------------------------------------------------
# Washout-specific figures (the cliff + the flow -> guild zonation)
# --------------------------------------------------------------------------
def washout_cliff(D, richness, *, mu_mean=0.30,
                  title="The washout cliff: luminal richness vs dilution rate"):
    """Equilibrium richness S*(D) against the dilution rate D across gut
    positions, with the growth-rate scale ``mu_mean`` marked — richness holds
    while taxa out-grow the flow (D < mu) then collapses once D crosses the
    growth-rate distribution (survival iff mu > D). The species-RETENTION law.
    """
    D = np.asarray(D, dtype=float)
    S = np.asarray(richness, dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=D, y=S, mode="lines+markers", name="equilibrium richness S*(D)",
        line=dict(color=CATEGORICAL[0], width=2.5),
        marker=dict(color=CATEGORICAL[0], size=9, line=dict(color=SURFACE, width=1.5)),
        hovertemplate="D=%{x:.3f}<br>S*=%{y:.1f}<extra></extra>",
    ))
    fig.add_vline(x=mu_mean, line=dict(color=MUTED, dash="dash", width=2))
    fig.add_annotation(x=mu_mean, y=float(np.max(S)) if S.size else 1.0,
                       text="D ≈ mean growth rate μ̄<br>(washout threshold)",
                       showarrow=False, yshift=6, font=dict(color=MUTED, size=12))
    fig.update_xaxes(title="dilution rate  D ~ 1/transit_time   (slow distal colon → fast proximal gut)")
    fig.update_yaxes(title="equilibrium luminal richness  S*", rangemode="tozero")
    return _apply_theme(fig, title)


def guild_zonation(D, simple, fiber, *,
                   title="Flow → metabolic-function zonation along the gut"):
    """Richness of the two metabolic guilds against dilution rate. The
    slow-growing fiber-fermenting SCFA guild washes out first (at lower D) while
    the fast-growing simple-sugar fermenters persist to higher flow — so fast
    proximal transit enriches the simple-sugar guild (Tropini 2017).
    """
    D = np.asarray(D, dtype=float)
    simple = np.asarray(simple, dtype=float)
    fiber = np.asarray(fiber, dtype=float)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=D, y=simple, mode="lines+markers", name="simple-sugar fermenters (fast growers)",
        line=dict(color=CATEGORICAL[1], width=2.5),
        marker=dict(color=CATEGORICAL[1], size=8),
        hovertemplate="D=%{x:.3f}<br>simple S=%{y:.1f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=D, y=fiber, mode="lines+markers", name="fiber-fermenting SCFA producers (slow growers)",
        line=dict(color=CATEGORICAL[0], width=2.5),
        marker=dict(color=CATEGORICAL[0], size=8),
        hovertemplate="D=%{x:.3f}<br>fiber S=%{y:.1f}<extra></extra>",
    ))
    fig.update_xaxes(title="dilution rate  D ~ 1/transit_time   (slow distal colon → fast proximal gut)")
    fig.update_yaxes(title="equilibrium guild richness", rangemode="tozero")
    return _apply_theme(fig, title)
