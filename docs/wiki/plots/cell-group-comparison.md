# Cell and group comparison

Full saved cell summaries and explicitly assigned recording/sample groups.

![Synthetic example of cell and group comparison](images/cell_group_comparison.webp)

[Open the full image](images/cell_group_comparison.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `statistics` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_group_comparison")
draw(
    'cell_group_comparison', run,
    stem='parity_A1',
    view='samples',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="cells"` when its inputs are present. Available views include `cells`, `samples`, `paired`, `box`, `violin`, `histogram`, `time_course`, `effects`.

| Parameter | Default | What it changes |
|---|---|---|
| `comparison_settings` | `{}` | Native comparison settings: metric, group_by, sample unit, cell summary, time window, trace processing and distribution options. |
| `comparison_conditions` | `[]` | Declared condition identifiers, display labels and colours, in plot order. |
| `comparison_recordings` | `[]` | Saved recordings and their condition, subject and pairing assignments; optional identities lists retain exact plot exclusions. |
