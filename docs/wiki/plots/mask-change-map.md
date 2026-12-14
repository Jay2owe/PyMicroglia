# Changes in one saved cell mask

Use this surveillance figure to inspect changes in one saved cell mask across the selected data.

![Synthetic example of changes in one saved cell mask](images/mask_change_map.webp)

[Open the full image](images/mask_change_map.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`, `raw`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("mask_change_map")
draw(
    'mask_change_map', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="map"` when its inputs are present. Available views include `map`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `identity` | `1` | which cell to draw |
| `source_frame_index` | `None` | Native source frame displayed; null selects an observed example without changing saved masks. |
| `coordinates` | `'cell'` | cell removes whole-pixel translation; recording preserves original image coordinates. |
