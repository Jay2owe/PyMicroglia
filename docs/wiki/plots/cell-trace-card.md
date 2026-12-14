# Original cell image and its measured traces

Use this review figure to inspect original cell image and its measured traces across the selected data.

![Synthetic example of original cell image and its measured traces](images/cell_trace_card.webp)

[Open the full image](images/cell_trace_card.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`, `raw`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_trace_card")
draw(
    'cell_trace_card', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="card"` when its inputs are present. Available views include `card`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `identity` | `1` | which cell to draw |
| `source_frame_index` | `None` | Native source frame displayed; null selects an observed example without changing saved masks. |
