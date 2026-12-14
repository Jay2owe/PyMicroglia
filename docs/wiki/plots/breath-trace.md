# Cell-footprint area gained, lost and retained between frames

Use this surveillance figure to inspect cell-footprint area gained, lost and retained between frames across the selected data.

![Synthetic example of cell-footprint area gained, lost and retained between frames](images/breath_trace.webp)

[Open the full image](images/breath_trace.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("breath_trace")
draw(
    'breath_trace', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="breath"` when its inputs are present. Available views include `breath`, `small_multiples`.

| Parameter | Default | What it changes |
|---|---|---|
| `cells` | `'12'` | which identities appear, comma separated, or how many longest-lived cells |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
