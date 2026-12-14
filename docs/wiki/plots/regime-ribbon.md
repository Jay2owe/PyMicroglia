# Size-and-movement subgroup assigned to every cell-frame

Use this behaviour figure to inspect size-and-movement subgroup assigned to every cell-frame across the selected data.

![Synthetic example of size-and-movement subgroup assigned to every cell-frame](images/regime_ribbon.webp)

[Open the full image](images/regime_ribbon.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `regime_profiles`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("regime_ribbon")
draw(
    'regime_ribbon', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="ribbon"` when its inputs are present. Available views include `ribbon`, `occupancy`, `profiles`.

| Parameter | Default | What it changes |
|---|---|---|
| `order` | `'dominant'` | row ordering used by a raster or ribbon Choices include dominant, first_appearance, switches. |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
