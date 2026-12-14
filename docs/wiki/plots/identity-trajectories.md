# Centroid paths with independent measured encodings

Use this motility figure to inspect centroid paths with independent measured encodings across the selected data.

![Synthetic example of centroid paths with independent measured encodings](images/identity_trajectories.webp)

[Open the full image](images/identity_trajectories.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `cell_summary`, `rhythms` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("identity_trajectories")
draw(
    'identity_trajectories', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="map"` when its inputs are present. Available views include `map`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'net_displacement_px'` | which measured columns the figure draws, comma separated; see its docstring |
| `trace_luts` | `None` | colour or colour map per trace, comma separated, matched to --metrics |
| `line_width_metric` | `''` | which per-cell numeric column sets trajectory line width; empty for one width |
| `line_width_range` | `[0.55, 2.8]` | smallest and largest widths as multiples of the default trajectory width |
| `line_dash_metric` | `''` | which per-cell column sets trajectory dashes; rhythm_period_band uses rhythm results |
| `rhythm_metric` | `'integrated_density_mean3'` | measurement whose rhythm result is compared between cells |
| `period_bins` | `[2.0, 12.0, 20.0, 28.0, 48.0]` | period-band boundaries in hours, comma separated |
