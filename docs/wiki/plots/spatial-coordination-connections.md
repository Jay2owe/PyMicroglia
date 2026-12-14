# Supported spatial connections

saved pair-level evidence on measured cell locations, preserving recording frames and temporal ordering.

![Synthetic example of supported spatial connections](images/spatial_coordination_connections.webp)

[Open the full image](images/spatial_coordination_connections.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `coordination_display_values.json`, `coordination_display_statistics.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("spatial_coordination_connections")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "spatial_coordination_connections"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'spatial_coordination_connections', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="map"` when its inputs are present. Available views include `map`, `evidence`.

| Parameter | Default | What it changes |
|---|---|---|
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
