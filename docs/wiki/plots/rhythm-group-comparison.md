# Rhythm-defined measurement groups

Use this rhythms figure to inspect rhythm-defined measurement groups across the selected data.

![Synthetic example of rhythm-defined measurement groups](images/rhythm_group_comparison.webp)

[Open the full image](images/rhythm_group_comparison.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `cells.json`, `summary.json`, `units.json`, `statistics.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("rhythm_group_comparison")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "rhythm_group_comparison"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'rhythm_group_comparison', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="cells"` when its inputs are present. Available views include `cells`, `samples`, `duration`, `missingness`.

| Parameter | Default | What it changes |
|---|---|---|
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
