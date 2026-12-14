# Per-cell measurement density

Use this review figure to inspect per-cell measurement density across the selected data.

![Synthetic example of per-cell measurement density](images/surveillance_not_translocation.webp)

[Open the full image](images/surveillance_not_translocation.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_summary`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("surveillance_not_translocation")
draw(
    'surveillance_not_translocation', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="density"` when its inputs are present. Available views include `density`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `('soma_step_px_gapless_median', 'turnover_index_median')` | which measured columns the figure draws, comma separated; see its docstring |
| `bins` | `14` | how many bands a histogram panel divides its range into |
| `density_lut` | `'viridis'` | colour map used for observation density |
| `density_summary` | `'none'` | summary over a density map: mean or none Choices include none, mean. |
