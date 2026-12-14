# Saved measurements over time

Use this rhythms figure to inspect saved measurements over time across the selected data.

![Synthetic example of saved measurements over time](images/rhythm_time_matrix.webp)

[Open the full image](images/rhythm_time_matrix.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `matrix_values.json`, `matrix_status.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("rhythm_time_matrix")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "rhythm_time_matrix"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'rhythm_time_matrix', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="matrix"` when its inputs are present. Available views include `matrix`, `status`.

| Parameter | Default | What it changes |
|---|---|---|
| `matrix_population` | `'any-significant'` | saved population: all, any-significant or significant:<measurement> |
| `matrix_order` | `'saved'` | shared row order: saved, identity or supported reference period |
| `matrix_reference` | `''` | saved measurement used for explicit period ordering |
| `matrix_representation` | `'raw'` | saved values: raw, filtered or detrended |
| `matrix_scale` | `'none'` | explicit Workbench display normalization method or none |
| `matrix_normalization_config` | `{}` | public Workbench normalization parameters |
| `matrix_rows` | `30` | maximum cells per recording page, shared across measurements |
| `matrix_metrics` | `[]` | saved measurements to show; empty includes all |
| `matrix_page` | `1` | one-based page of saved time matrices |
