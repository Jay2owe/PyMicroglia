# Declared comparisons

Use this review figure to inspect declared comparisons across the selected data.

![Synthetic example of declared comparisons](images/contrast_forest.webp)

[Open the full image](images/contrast_forest.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `statistics` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("contrast_forest")
draw(
    'contrast_forest', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="effects"` when its inputs are present. Available views include `effects`, `correction`, `design`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `[]` | which measured columns the figure draws, comma separated; see its docstring |
| `order` | `'family'` | row ordering used by a raster or ribbon Choices include family, effect, significance. |
