# Cell-centre spatial range relative to cell size

Use this review figure to inspect cell-centre spatial range relative to cell size across the selected data.

![Synthetic example of cell-centre spatial range relative to cell size](images/territory_anchoring.webp)

[Open the full image](images/territory_anchoring.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_summary`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("territory_anchoring")
draw(
    'territory_anchoring', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="anchoring"` when its inputs are present. Available views include `anchoring`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `min_coverage` | `0.8` | least share of a window a cell must be observed in before its windowed summary is drawn |
