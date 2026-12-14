# Gaps in tissue coverage over time

Spatial summaries of accepted tracked cells; these maps do not establish synchrony, propagation or communication.

![Synthetic example of gaps in tissue coverage over time](images/tissue_coverage_gaps.webp)

[Open the full image](images/tissue_coverage_gaps.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `sholl` (optional), `labels`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("tissue_coverage_gaps")
draw(
    'tissue_coverage_gaps', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="field"` when its inputs are present. Available views include `field`, `coverage`.

| Parameter | Default | What it changes |
|---|---|---|
| `spatial_panel_inches` | `6.0` | minimum width of each spatial panel in inches |
| `spatial_cmap` | `None` | colour map for the selected spatial values |
| `snapshot_hours` | `[]` | recording hours to draw; nearest actual frames, no interpolation |
| `snapshot_count` | `1` | number of snapshots: 1 shows the final frame (default); explicit snapshot_hours take precedence |
| `show_history` | `False` | show the complete time trace instead of only selected snapshots |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
