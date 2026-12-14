# How cell tracks began, ended and divided

Use this review figure to inspect how cell tracks began, ended and divided across the selected data.

![Synthetic example of how cell tracks began, ended and divided](images/cell_lifecycle_events.webp)

[Open the full image](images/cell_lifecycle_events.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `lifecycle_cells`, `lifecycle_events`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_lifecycle_events")
draw(
    'cell_lifecycle_events', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="timelines"` when its inputs are present. Available views include `timelines`, `ledger`, `timing`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `order` | `'start'` | row ordering used by a raster or ribbon Choices include start, event, identity. |
| `max_cells` | `0` | most lanes drawn, cells with an event first; 0 draws every cell |
| `lineage` | `True` | join a parent's lane to a daughter's first frame (true/false) |
| `show` | `['born', 'died']` | which lifecycle events a panel counts, comma separated |
| `bin_hours` | `6.0` | width of one bin on an hours axis |
| `show_censored` | `False` | include the recording's own start and end as events (true/false) |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
