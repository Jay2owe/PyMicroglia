# How centroid displacement grows with elapsed time

Saved centroid displacement curves and their fitted growth exponents; the exponent does not establish a movement mechanism.

![Synthetic example of how centroid displacement grows with elapsed time](images/displacement_curves.webp)

[Open the full image](images/displacement_curves.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `msd_curves`, `cell_summary`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("displacement_curves")
draw(
    'displacement_curves', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="curves"` when its inputs are present. Available views include `curves`, `alpha`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'msd_alpha'` | which measured columns the figure draws, comma separated; see its docstring |
| `max_lag` | `None` | largest lag drawn, in frames unless the figure says hours |
| `bins` | `18` | how many bands a histogram panel divides its range into |
