# Gross footprint exchange against net size change

Use this surveillance figure to inspect gross footprint exchange against net size change across the selected data.

![Synthetic example of gross footprint exchange against net size change](images/conservation_ledger.webp)

[Open the full image](images/conservation_ledger.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("conservation_ledger")
draw(
    'conservation_ledger', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="ledger"` when its inputs are present. Available views include `ledger`, `cancelled`, `against_size`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'area_px'` | which measured columns the figure draws, comma separated; see its docstring |
| `bins` | `24` | how many bands a histogram panel divides its range into |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
