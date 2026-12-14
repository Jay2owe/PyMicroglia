# Support for a shared state vocabulary

saved acceptance criteria and honest no-state or unavailable outcomes.

![Synthetic example of support for a shared state vocabulary](images/state_support_summary.webp)

[Open the full image](images/state_support_summary.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `state_display_values.json`, `state_display_statistics.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("state_support_summary")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "state_support_summary"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'state_support_summary', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="criteria"` when its inputs are present. Available views include `criteria`, `outcomes`.

| Parameter | Default | What it changes |
|---|---|---|
| `state_page_size` | `10` | maximum saved support criteria per state diagnostic page |
| `state_feature_page_size` | `4` | maximum original-unit measurements per accepted-state profile page |
| `state_display_order` | `None` | comma-separated order containing every accepted saved state ID |
| `state_display_names` | `{}` | JSON object mapping accepted state IDs to display labels |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
