# Observed cell outlines through time

Use this morphology figure to inspect observed cell outlines through time across the selected data.

![Synthetic example of observed cell outlines through time](images/cell_time_sculpture.webp)

[Open the full image](images/cell_time_sculpture.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_time_sculpture")
draw(
    'cell_time_sculpture', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="outlines"` when its inputs are present. Available views include `outlines`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `identity` | `1` | which cell to draw |
| `coordinates` | `'cell'` | cell removes whole-pixel translation; recording preserves original image coordinates. |
| `elevation` | `25.0` | Vertical camera viewing angle of the time sculpture; affects display only. |
| `azimuth` | `-55.0` | Horizontal camera viewing angle of the time sculpture; affects display only. |
