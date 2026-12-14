# Agreement between detected rhythms

Use this rhythms figure to inspect agreement between detected rhythms across the selected data.

![Synthetic example of agreement between detected rhythms](images/rhythm_agreement.webp)

[Open the full image](images/rhythm_agreement.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `summary.json`, `units.json`, `pairs.json`, `families.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("rhythm_agreement")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "rhythm_agreement"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'rhythm_agreement', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="matrix"` when its inputs are present. Available views include `matrix`, `counts`, `unit_agreement`, `fractions`.

| Parameter | Default | What it changes |
|---|---|---|
| `overview_columns` | `12` | maximum measurements per overview page |
| `overview_rows` | `18` | maximum cells per overview matrix page; preserves all requested cells |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
