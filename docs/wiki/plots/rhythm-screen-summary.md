# Detection and period support

Use this rhythms figure to inspect detection and period support across the selected data.

![Synthetic example of detection and period support](images/rhythm_screen_summary.webp)

[Open the full image](images/rhythm_screen_summary.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `screen_results.json`, `screen_families.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("rhythm_screen_summary")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "rhythm_screen_summary"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'rhythm_screen_summary', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="fraction"` when its inputs are present. Available views include `fraction`, `periods`.

| Parameter | Default | What it changes |
|---|---|---|
| `overview_page` | `1` | one-based page of the complete saved rhythm screen |
| `overview_rows` | `30` | maximum cells per overview matrix page; preserves all requested cells |
| `overview_columns` | `8` | maximum measurements per overview page |
