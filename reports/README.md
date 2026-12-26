# Reports

General-audience, interactive explainers for the island-biogeography investigation.

These are hand-curated, self-contained HTML pages written for readers outside the
project — not the workbench's machine-generated reviewer report (that lives in
`workspace/reports/`). Each file is standalone: open it in a browser, no build step,
no server. Every figure is driven by the investigation's own recorded results
(decoded simulation series and the persisted parameter-sweep grids), so the charts
show real data rather than mockups.

| Report | What it covers |
|---|---|
| [`the-theory-of-islands.html`](the-theory-of-islands.html) | MacArthur–Wilson equilibrium theory rebuilt as process-bigraph models and pushed across four layers, ending in the gut as an archipelago of crypt-islands. Interactive: the colonization–extinction crossing, the washout cliff, guild zonation, the crypt-refuge pulse, and the resilience phase map. |

## Conventions

- One self-contained `.html` per report (data inlined; theme-aware light/dark).
- Charts are custom SVG — no external chart library — and read their colors from
  the page's CSS variables, so they re-render correctly on a theme toggle.
- Quantitative content traces to the studies under `workspace/studies/`; the data
  for each figure is decoded from the study's rendered visualizations or its
  persisted grid (e.g. `gut-refugium-resilience-threshold/grid/phase_map.parquet`).
- These are companions to the technical record, written in plain sentence case for
  a general audience. They do not replace the per-study `study.yaml` or the
  workbench report.
