# Neighbour coordination across the tissue

Spatial summaries of accepted tracked cells; these maps do not establish synchrony, propagation or communication.

![Synthetic example of neighbour coordination across the tissue](images/neighbour_coordination.webp)

[Open the full image](images/neighbour_coordination.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `sholl` (optional), `labels`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("neighbour_coordination")
draw(
    'neighbour_coordination', run,
    stem='parity_A1',
    spatial_neighbours=1,
    spatial_metric='corrected_mean',
    min_observations=6,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="connections"` when its inputs are present. Available views include `connections`, `null`.

| Parameter | Default | What it changes |
|---|---|---|
| `spatial_metric` | `'radial_occupancy'` | numeric metric mapped through space; radial_occupancy is a derived shortcut |
| `display` | `'standardized'` | which representation of the selected measurement is drawn |
| `detrend` | `None` | Baseline-removal method applied before extended period estimation. |
| `detrend_window_hours` | `None` | Biological-time window for local baseline removal before period estimation; not a period search bound. |
| `spatial_centre` | `'soma'` | position and optional displacement use soma or centroid |
| `spatial_panel_inches` | `6.0` | minimum width of each spatial panel in inches |
| `spatial_cmap` | `None` | colour map for the selected spatial values |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
| `annulus_support` | `0.5` | smallest observable fraction of every radial annulus required for a frame |
| `scaling` | `'cell'` | which ring width to read: cell or global |
| `max_inferred_fraction` | `1.0` | exclude cell-frame metrics above this tracker-reconstructed pixel fraction |
| `spatial_neighbours` | `3` | nearest neighbours per cell; symmetric union defines the spatial graph |
| `spatial_permutations` | `999` | whole-trace spatial permutations for the field-level comparison |
| `spatial_seed` | `20260907` | reproducible seed for spatial permutation tests |
| `min_observations` | `24` | fewest measured timepoints required before a trace is tested |
