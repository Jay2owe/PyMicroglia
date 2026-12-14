# Measurement lag profiles

full saved physical lag grids, coefficient uncertainty and observation coverage.

![Synthetic example of measurement lag profiles](images/measurement_lag_profiles.webp)

[Open the full image](images/measurement_lag_profiles.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `lag_results.json`, `lag_profiles.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("measurement_lag_profiles")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "measurement_lag_profiles"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'measurement_lag_profiles', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="coefficients"` when its inputs are present. Available views include `coefficients`, `support`.

| Parameter | Default | What it changes |
|---|---|---|
| `cells_per_page` | `2` | maximum selected relationship cells per complete report page |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
| `display_lag_range_hours` | `None` | two physical hours limiting display of a complete saved lag search |
