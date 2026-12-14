# Intervention response overview

complete original-cell outcomes, before/after summaries, conditional-model effects and biological-sample control contrasts.

![Synthetic example of intervention response overview](images/intervention_response_overview.webp)

[Open the full image](images/intervention_response_overview.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `intervention_display_values.json`, `intervention_display_statistics.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("intervention_response_overview")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "intervention_response_overview"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'intervention_response_overview', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="coverage"` when its inputs are present. Available views include `coverage`, `before_after`, `changes`, `controls`.

| Parameter | Default | What it changes |
|---|---|---|
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
