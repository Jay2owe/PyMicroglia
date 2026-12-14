# Large cell-footprint changes through time

Use this surveillance figure to inspect large cell-footprint changes through time across the selected data.

![Synthetic example of large cell-footprint changes through time](images/upheaval_events.webp)

[Open the full image](images/upheaval_events.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `labels`, `raw`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("upheaval_events")
draw(
    'upheaval_events', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="raster"` when its inputs are present. Available views include `raster`, `rates`, `tiles`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'jaccard'` | which measured columns the figure draws, comma separated; see its docstring |
| `quantile` | `0.05` | data quantile used to define an event threshold |
| `cells` | `'3'` | which identities appear, comma separated, or how many longest-lived cells |
| `crop_padding` | `0.25` | empty border around an image crop as a fraction of the measured object span |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
