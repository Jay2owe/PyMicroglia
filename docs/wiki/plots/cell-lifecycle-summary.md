# Track events across the recording

Use this review figure to inspect track events across the recording across the selected data.

![Synthetic example of track events across the recording](images/cell_lifecycle_summary.webp)

[Open the full image](images/cell_lifecycle_summary.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `lifecycle_cells`, `lifecycle_events`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_lifecycle_summary")
draw(
    'cell_lifecycle_summary', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="fates"` when its inputs are present. Available views include `fates`, `accumulation`, `families`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `show` | `None` | which lifecycle events a panel counts, comma separated |
| `max_families` | `0` | most families drawn on the lineage panel; 0 draws every one |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
