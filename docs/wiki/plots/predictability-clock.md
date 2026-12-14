# Next-state mismatch over an explicitly declared cycle

Use this behaviour figure to inspect next-state mismatch over an explicitly declared cycle across the selected data.

![Synthetic example of next-state mismatch over an explicitly declared cycle](images/predictability_clock.webp)

[Open the full image](images/predictability_clock.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `regime_profiles`, `regime_transitions`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("predictability_clock")
draw(
    'predictability_clock', run,
    stem='parity_A1',
    period_hours=24.0,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="error"` when its inputs are present. Available views include `error`, `by_regime`, `dial`.

| Parameter | Default | What it changes |
|---|---|---|
| `bins` | `12` | how many bands a histogram panel divides its range into |
| `shuffles` | `200` | number of shuffled null replicates |
| `period_hours` | `None` | cycle length used to wrap phase displays, in hours |
| `hour_ticks` | `6.0` | hours between ticks on a time axis; a factor or multiple of 24 |
