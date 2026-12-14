# Measurement relationship overview

separate saved within-cell effects, cell-summary associations and supported delays.

![Synthetic example of measurement relationship overview](images/measurement_relationship_overview.webp)

[Open the full image](images/measurement_relationship_overview.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `rel_within.json`, `rel_lag.json`, `rel_between.json`, `rel_summaries.json`, `rel_members.json`, `rel_units.json`, `rel_inventory.json`, `rel_measurements.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("measurement_relationship_overview")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "measurement_relationship_overview"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'measurement_relationship_overview', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="within_cells"` when its inputs are present. Available views include `within_cells`, `between_cells`, `delays`.

| Parameter | Default | What it changes |
|---|---|---|
| `matrix_block_size` | `4` | maximum measurement rows and columns per relationship matrix page |
| `summary_level` | `'all_cells'` | saved relationship summary to display: all_cells or across_samples |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
| `measurement_order` | `None` | comma-separated order containing every requested relationship measurement |
