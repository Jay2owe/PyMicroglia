# Phase difference against distance between cells

Use this coupling figure to inspect phase difference against distance between cells across the selected data.

![Synthetic example of phase difference against distance between cells](images/independence_map.webp)

[Open the full image](images/independence_map.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `coupling`, `rhythms`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("independence_map")
draw(
    'independence_map', run,
    stem='parity_A1',
    metrics=['corrected_mean'],
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="distance"` when its inputs are present. Available views include `distance`, `field`, `measures`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['integrated_density_mean3']` | which measured columns the figure draws, comma separated; see its docstring |
| `bins` | `24` | how many bands a histogram panel divides its range into |
| `trace_luts` | `'twilight_shifted'` | colour or colour map per trace, comma separated, matched to --metrics |
