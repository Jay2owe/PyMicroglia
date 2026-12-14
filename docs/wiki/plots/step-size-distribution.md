# Frame-to-frame step size distribution

Positive steps measured between consecutive observations; gaps are excluded by the selected gapless metric.

![Synthetic example of frame-to-frame step size distribution](images/step_size_distribution.webp)

[Open the full image](images/step_size_distribution.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("step_size_distribution")
draw(
    'step_size_distribution', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="distribution"` when its inputs are present. Available views include `distribution`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'step_px_gapless'` | which measured columns the figure draws, comma separated; see its docstring |
| `bins` | `45` | how many bands a histogram panel divides its range into |
| `trace_luts` | `None` | colour or colour map per trace, comma separated, matched to --metrics |
