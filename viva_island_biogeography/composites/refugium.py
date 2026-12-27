"""Composite generator: the crypt/mucus refugium rescuing the gut lumen.

One gut site as a coupled lumen + crypt/mucus refugium (:class:`MucosalRefugiumProcess`),
run through a washout / antibiotic **pulse** so the run shows resilience directly:
the sheltered refugium survives the pulse and reseeds the lumen afterwards
(colonization resistance; lee2013bacterial, tropini2017gut). Swapping the refugium
to non-protective (``refugium_extinction`` high, ``reseed_rate`` 0) is the matched
control — a parameter swap, not a different model — so the recovery gap is the
resilience the refugium buys. Builds on the lumen washout model (gut-washout).
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from process_bigraph.composite_generator import composite_generator

from ..core import register_processes
from ..types import register_types
from ..viz import CATEGORICAL, MUTED, SURFACE, _apply_theme, write_html  # noqa: F401


def build_refugium_document(
    *,
    n_pool=80, dilution_rate=0.45, pulse_dilution=5.0, pulse_start=150, pulse_end=180,
    colonization_base=0.1, persist_extinction=0.02, washout_extinction=0.8,
    refugium_extinction=0.02, reseed_rate=0.25, mu_mean=0.30, mu_sd=0.10,
    mu_min=0.05, mu_max=0.60, pool_seed=12345, interval=1.0, seed=0,
):
    """Assemble the process-bigraph document for one lumen+refugium gut site."""
    node = {
        "_type": "process",
        "address": "local:MucosalRefugiumProcess",
        "config": {
            "name": "gut_site", "n_pool": n_pool, "dilution_rate": dilution_rate,
            "pulse_dilution": pulse_dilution, "pulse_start": pulse_start, "pulse_end": pulse_end,
            "colonization_base": colonization_base, "persist_extinction": persist_extinction,
            "washout_extinction": washout_extinction, "refugium_extinction": refugium_extinction,
            "reseed_rate": reseed_rate, "mu_mean": mu_mean, "mu_sd": mu_sd,
            "mu_min": mu_min, "mu_max": mu_max, "pool_seed": pool_seed, "seed": seed,
        },
        "interval": interval,
        "inputs": {},
        "outputs": {
            "lumen_richness": ["lumen_richness"],
            "refugium_richness": ["refugium_richness"],
            "system_richness": ["system_richness"],
        },
    }
    return {
        "lumen_richness": 0.0, "refugium_richness": 0.0, "system_richness": 0.0,
        "site": node,
        "emitter": {
            "_type": "step",
            "address": "local:RAMEmitter",
            "config": {"emit": {
                "lumen_richness": "float", "refugium_richness": "float",
                "system_richness": "float", "time": "float",
            }},
            "inputs": {
                "lumen_richness": ["lumen_richness"],
                "refugium_richness": ["refugium_richness"],
                "system_richness": ["system_richness"],
                "time": ["global_time"],
            },
        },
    }


@composite_generator(
    name="refugium_rescue",
    description=(
        "One gut site as a coupled lumen + crypt/mucus refugium under a washout "
        "pulse: the sheltered refugium survives the pulse and reseeds the lumen "
        "(colonization resistance; Lee 2013, Tropini 2017). A non-protective "
        "refugium is the matched control. Builds on the lumen washout model."
    ),
    parameters={
        "n_pool": {"type": "integer", "default": 80, "description": "Mainland taxa-pool size"},
        "dilution_rate": {"type": "float", "default": 0.45, "description": "Baseline lumen dilution D (> mu_mean, so the lumen is already washout-limited)"},
        "pulse_dilution": {"type": "float", "default": 5.0, "description": "Lumen dilution during the antibiotic/flow pulse (clears the lumen)"},
        "pulse_start": {"type": "integer", "default": 150, "description": "Pulse start tick"},
        "pulse_end": {"type": "integer", "default": 180, "description": "Pulse end tick"},
        "refugium_extinction": {"type": "float", "default": 0.02, "description": "Crypt/mucus extinction (low = protective; raise to make it non-protective)"},
        "reseed_rate": {"type": "float", "default": 0.25, "description": "Crypt<->lumen reseeding probability (0 = no refuge coupling)"},
        "washout_extinction": {"type": "float", "default": 0.8, "description": "Lumen extinction when D >= mu_i"},
        "persist_extinction": {"type": "float", "default": 0.02, "description": "Lumen baseline turnover when the taxon out-grows the flow"},
        "colonization_base": {"type": "float", "default": 0.1, "description": "Fixed immigration into the refugium / lumen"},
        "mu_mean": {"type": "float", "default": 0.30, "description": "Mean taxon growth rate"},
        "mu_sd": {"type": "float", "default": 0.10, "description": "SD of taxon growth rates"},
        "pool_seed": {"type": "integer", "default": 12345, "description": "Taxon growth-rate pool seed"},
        "interval": {"type": "float", "default": 1.0, "description": "Generations per tick (keep 1.0)"},
        "seed": {"type": "integer", "default": 0, "description": "RNG seed"},
    },
    emitters=[{"address": "local:ParquetEmitter",
               "paths": ["lumen_richness", "refugium_richness", "system_richness"]}],
    core_extensions=[register_types, register_processes],
)
def refugium_rescue(
    core=None, *, n_pool=80, dilution_rate=0.45, pulse_dilution=5.0, pulse_start=150,
    pulse_end=180, refugium_extinction=0.02, reseed_rate=0.25, washout_extinction=0.8,
    persist_extinction=0.02, colonization_base=0.1, mu_mean=0.30, mu_sd=0.10,
    pool_seed=12345, interval=1.0, seed=0,
):
    return build_refugium_document(
        n_pool=n_pool, dilution_rate=dilution_rate, pulse_dilution=pulse_dilution,
        pulse_start=pulse_start, pulse_end=pulse_end, refugium_extinction=refugium_extinction,
        reseed_rate=reseed_rate, washout_extinction=washout_extinction,
        persist_extinction=persist_extinction, colonization_base=colonization_base,
        mu_mean=mu_mean, mu_sd=mu_sd, pool_seed=pool_seed, interval=interval, seed=seed)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def refugium_timeseries(t, lumen, refugium, *, pulse=None,
                        title="Crypt refugium survives the pulse and reseeds the lumen"):
    """Richness time series for one run: the lumen collapses during the washout
    pulse while the sheltered refugium holds, then the refugium reseeds the lumen.
    """
    t = np.asarray(t, dtype=float)
    fig = go.Figure()
    if pulse:
        fig.add_vrect(x0=pulse[0], x1=pulse[1], fillcolor=MUTED, opacity=0.12, line_width=0,
                      annotation_text="washout / antibiotic pulse", annotation_position="top left")
    fig.add_trace(go.Scatter(x=t, y=np.asarray(refugium, float), mode="lines",
        name="crypt / mucus refugium", line=dict(color=CATEGORICAL[2], width=2.5),
        hovertemplate="t=%{x:.0f}<br>refugium S=%{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=np.asarray(lumen, float), mode="lines",
        name="lumen", line=dict(color=CATEGORICAL[0], width=2.5),
        hovertemplate="t=%{x:.0f}<br>lumen S=%{y:.1f}<extra></extra>"))
    fig.update_xaxes(title="generation")
    fig.update_yaxes(title="richness (taxa present)", rangemode="tozero")
    return _apply_theme(fig, title)


def resilience_comparison(t, lumen_with, lumen_without, *, pulse=None,
                          title="Colonization resistance: lumen recovery with vs without a refugium"):
    """Lumen richness through the pulse, WITH a protective refugium vs WITHOUT —
    the recovery gap is the resilience the refugium buys."""
    t = np.asarray(t, dtype=float)
    fig = go.Figure()
    if pulse:
        fig.add_vrect(x0=pulse[0], x1=pulse[1], fillcolor=MUTED, opacity=0.12, line_width=0,
                      annotation_text="washout / antibiotic pulse", annotation_position="top left")
    fig.add_trace(go.Scatter(x=t, y=np.asarray(lumen_with, float), mode="lines",
        name="with crypt refugium (reseeded)", line=dict(color=CATEGORICAL[2], width=2.5),
        hovertemplate="t=%{x:.0f}<br>lumen S=%{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=np.asarray(lumen_without, float), mode="lines",
        name="no refugium (collapsed)", line=dict(color=CATEGORICAL[7], width=2.5, dash="dash"),
        hovertemplate="t=%{x:.0f}<br>lumen S=%{y:.1f}<extra></extra>"))
    fig.update_xaxes(title="generation")
    fig.update_yaxes(title="lumen richness (taxa present)", rangemode="tozero")
    return _apply_theme(fig, title)


def resilience_phase_map(reseed_vals, eref_vals, lumen_pulse_min, floor, *,
                         title="Resilience phase map: where a crypt refuge rescues the lumen"):
    """Decision view — a swept (reseed_rate x refugium_extinction) grid coloured by
    how well the lumen stays seeded through the pulse (lumen_pulse_min), with the
    PASS/FAIL boundary drawn at ``floor``. ``lumen_pulse_min`` is a 2-D array
    indexed [eref_i][reseed_j]. Identifies BOTH the resilient and the collapse
    regions and locates the threshold, rather than showing a single run."""
    z = np.asarray(lumen_pulse_min, dtype=float)
    fig = go.Figure(go.Heatmap(
        x=[f"{v:.2f}" for v in reseed_vals],
        y=[f"{v:.2f}" for v in eref_vals],
        z=z, colorscale="YlGnBu", colorbar=dict(title="lumen taxa<br>at pulse trough"),
        hovertemplate="reseed=%{x}<br>refugium_extinction=%{y}<br>lumen trough S=%{z:.1f}<extra></extra>"))
    # PASS/FAIL boundary at the resilience floor
    fig.add_trace(go.Contour(
        x=[f"{v:.2f}" for v in reseed_vals], y=[f"{v:.2f}" for v in eref_vals], z=z,
        showscale=False, contours=dict(start=floor, end=floor, size=1, coloring="none"),
        line=dict(color=CATEGORICAL[7], width=2.5, dash="dash"),
        hoverinfo="skip", name=f"resilience threshold (S={floor:.0f})"))
    fig.update_xaxes(title="crypt<->lumen reseed rate", type="category")
    fig.update_yaxes(title="refugium extinction (lower = more protective)", type="category",
                     autorange="reversed")
    return _apply_theme(fig, title)
