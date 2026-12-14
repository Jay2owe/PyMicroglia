# Per-cell territory coverage and pixel revisits

Use this spatial figure to inspect per-cell territory coverage and pixel revisits across the selected data.

![Synthetic example of per-cell territory coverage and pixel revisits](images/patch_ledger.webp)

[Open the full image](images/patch_ledger.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_summary`, `cell_frame`, `labels`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("patch_ledger")
draw(
    'patch_ledger', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="revisit"` when its inputs are present. Available views include `revisit`, `coverage`, `core`.

| Parameter | Default | What it changes |
|---|---|---|
| `contour` | `0.5` | occupancy-frequency contour as a share of observed frames |
| `metrics` | `'core_share'` | which measured columns the figure draws, comma separated; see its docstring |
| `bins` | `20` | how many bands a histogram panel divides its range into |
| `cells` | `'16'` | which identities appear, comma separated, or how many longest-lived cells |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
| `shuffles` | `1000` | number of shuffled null replicates |
