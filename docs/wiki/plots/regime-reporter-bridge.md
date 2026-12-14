# Reporter signal inside and outside one shape regime

Use this behaviour figure to inspect reporter signal inside and outside one shape regime across the selected data.

![Synthetic example of reporter signal inside and outside one shape regime](images/regime_reporter_bridge.webp)

[Open the full image](images/regime_reporter_bridge.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `regime_profiles`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("regime_reporter_bridge")
draw(
    'regime_reporter_bridge', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="paired"` when its inputs are present. Available views include `paired`, `triggered`, `plane`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['punctateness', 'integrated_density_mean3']` | which measured columns the figure draws, comma separated; see its docstring |
| `regime` | `None` | regime number used for a within-cell contrast |
| `window` | `6` | frames either side of an aligned event |
| `bins` | `24` | how many bands a histogram panel divides its range into |
