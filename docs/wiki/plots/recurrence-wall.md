# Returns to previous measured states

Use this coupling figure to inspect returns to previous measured states across the selected data.

![Synthetic example of returns to previous measured states](images/recurrence_wall.webp)

[Open the full image](images/recurrence_wall.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `recurrence`, `recurrence_quantification`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("recurrence_wall")
draw(
    'recurrence_wall', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="wall"` when its inputs are present. Available views include `wall`, `rate`, `quantified`.

| Parameter | Default | What it changes |
|---|---|---|
| `cells` | `'9'` | which identities appear, comma separated, or how many longest-lived cells |
| `hour_ticks` | `3.0` | hours between ticks on a time axis; a factor or multiple of 24 |
