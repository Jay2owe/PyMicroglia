# Cells on screen, persistence and lifespan

Use this review figure to inspect cells on screen, persistence and lifespan across the selected data.

![Synthetic example of cells on screen, persistence and lifespan](images/cells_on_screen.webp)

[Open the full image](images/cells_on_screen.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `presence_frame`, `presence`, `cell_summary`, `history_gap_frames` (optional), `history_lifespans` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cells_on_screen")
draw(
    'cells_on_screen', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="counts"` when its inputs are present. Available views include `counts`, `foreground`, `persistence`, `lifespan`, `arrivals`, `coverage`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `order` | `'first_appearance'` | row ordering used by a raster or ribbon |
| `bins` | `20` | how many bands a histogram panel divides its range into |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
