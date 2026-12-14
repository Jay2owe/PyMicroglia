# Recording-time and peak-aligned population traces

Use this rhythms figure to inspect recording-time and peak-aligned population traces across the selected data.

![Synthetic example of recording-time and peak-aligned population traces](images/own_clock_composite.webp)

[Open the full image](images/own_clock_composite.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `rhythms`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("own_clock_composite")
draw(
    'own_clock_composite', run,
    stem='parity_A1',
    metrics=['corrected_mean', 'turnover_index'],
    detrend='none',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="wall_clock"` when its inputs are present. Available views include `wall_clock`, `realigned`, `carried`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['integrated_density_mean3', 'turnover_index', 'ramification_index']` | which measured columns the figure draws, comma separated; see its docstring |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
| `detrend` | `None` | Baseline-removal method applied before extended period estimation. |
| `detrend_window_hours` | `None` | Biological-time window for local baseline removal before period estimation; not a period search bound. |
