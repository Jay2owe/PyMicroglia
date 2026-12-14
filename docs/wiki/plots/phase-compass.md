# Within-cell metric coupling across time lags

Use this coupling figure to inspect within-cell metric coupling across time lags across the selected data.

![Synthetic example of within-cell metric coupling across time lags](images/phase_compass.webp)

[Open the full image](images/phase_compass.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `lag_profiles`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("phase_compass")
draw(
    'phase_compass', run,
    stem='parity_A1',
    metrics=['area_px:turnover_index'],
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="profile"` when its inputs are present. Available views include `profile`, `per_cell`, `pairs`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['turnover_index:integrated_density_mean3']` | which measured columns the figure draws, comma separated; see its docstring |
| `max_lag` | `12.0` | largest lag drawn, in frames unless the figure says hours |
