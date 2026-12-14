# Responses around ranked measured frames

Use this surveillance figure to inspect responses around ranked measured frames across the selected data.

![Synthetic example of responses around ranked measured frames](images/breakout_triggered_average.webp)

[Open the full image](images/breakout_triggered_average.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("breakout_triggered_average")
draw(
    'breakout_triggered_average', run,
    stem='parity_A1',
    metrics=['area_px', 'ramification_index', 'corrected_mean'],
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="triggered"` when its inputs are present. Available views include `triggered`, `alignment`, `comparison`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['area_px', 'ramification_index', 'integrated_density_mean3']` | which measured columns the figure draws, comma separated; see its docstring |
| `event_metric` | `'turnover_index'` | which measured column ranks the frames used as alignment events |
| `event_direction` | `'high'` | how event frames are ranked: high values, low values, or within-cell deviation |
| `top_events` | `1` | number of top-ranked frames retained per cell |
| `window` | `12` | frames either side of an aligned event |
