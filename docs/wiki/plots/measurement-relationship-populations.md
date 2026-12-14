# Measurement relationship populations

complete eligible cell effects, saved sample summaries, scalar pairs and delay resolution.

![Synthetic example of measurement relationship populations](images/measurement_relationship_populations.webp)

[Open the full image](images/measurement_relationship_populations.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `population_members.json`, `population_summaries.json`, `population_units.json`, `scalar_pairs.json`, `scalar_units.json`, `scalar_results.json`, `scalar_measurements.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("measurement_relationship_populations")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "measurement_relationship_populations"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'measurement_relationship_populations', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="cells"` when its inputs are present. Available views include `cells`, `samples`.

| Parameter | Default | What it changes |
|---|---|---|
| `population_groups_per_page` | `8` | maximum complete saved sample/recording groups per population page |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
| `population_group_order` | `None` | comma-separated complete sample:/recording: group order |
