# Per-cell changes between declared windows

Use this surveillance figure to inspect per-cell changes between declared windows across the selected data.

![Synthetic example of per-cell changes between declared windows](images/change_ledger.webp)

[Open the full image](images/change_ledger.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `window_change`, `cell_summary_windowed`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("change_ledger")
draw(
    'change_ledger', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="ledger"` when its inputs are present. Available views include `ledger`, `paired`, `spread`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `[]` | which measured columns the figure draws, comma separated; see its docstring |
| `min_coverage` | `0.5` | least share of a window a cell must be observed in before its windowed summary is drawn |
| `bins` | `24` | how many bands a histogram panel divides its range into |
