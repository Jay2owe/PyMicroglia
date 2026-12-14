# Radial occupancy from soma over time

Use this morphology figure to inspect radial occupancy from soma over time across the selected data.

![Synthetic example of radial occupancy from soma over time](images/sholl_kymograph.webp)

[Open the full image](images/sholl_kymograph.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `sholl`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("sholl_kymograph")
draw(
    'sholl_kymograph', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="kymograph"` when its inputs are present. Available views include `kymograph`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'occupancy'` | which measured columns the figure draws, comma separated; see its docstring Choices include occupancy, intersections. |
| `ring_count` | `None` | number of Sholl rings retained for display |
| `cells` | `'12'` | which identities appear, comma separated, or how many longest-lived cells |
| `scaling` | `'cell'` | which ring width to read: cell or global Choices include cell, global. |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
