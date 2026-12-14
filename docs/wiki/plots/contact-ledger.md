# Contact-pair measurement similarity

Use this coupling figure to inspect contact-pair measurement similarity across the selected data.

![Synthetic example of contact-pair measurement similarity](images/contact_ledger.webp)

[Open the full image](images/contact_ledger.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `contacts`, `cell_summary`, `rhythms` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("contact_ledger")
draw(
    'contact_ledger', run,
    stem='parity_A1',
    metrics=['area_px'],
    rhythm_metric='corrected_mean',
    shuffles=100,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="pairs"` when its inputs are present. Available views include `pairs`, `overall`, `duration`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['rhythmic', 'best_period_hours', 'best_phase_fraction', 'area_px', 'integrated_density_mean3', 'mean_speed', 'turnover_index', 'ramification_index']` | which measured columns the figure draws, comma separated; see its docstring |
| `rhythm_metric` | `'integrated_density_mean3'` | measurement whose rhythm result is compared between cells |
| `dilation` | `None` | one or two contact radii in pixels, comma separated |
| `min_hours` | `1.0` | minimum contact duration retained, in hours |
| `max_pairs` | `30` | maximum longest-contacting pairs shown in a pair ledger; 0 shows all |
| `shuffles` | `10000` | number of shuffled null replicates |
