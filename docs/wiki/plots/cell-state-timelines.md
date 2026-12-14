# Cell states in original recording time

saved physical interval widths, typed unknowns and complete cell pagination.

![Synthetic example of cell states in original recording time](images/cell_state_timelines.webp)

[Open the full image](images/cell_state_timelines.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `timeline_exposures.json`, `timeline_cells.json`, `timeline_assignments.json`, `timeline_states.json`, `timeline_inventory.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("cell_state_timelines")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "cell_state_timelines"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'cell_state_timelines', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="intervals"` when its inputs are present. Available views include `intervals`, `observations`, `membership`.

| Parameter | Default | What it changes |
|---|---|---|
| `state_cells_per_page` | `6` | maximum original-clock cell timelines per page |
| `state_cell_order` | `None` | JSON list containing every complete source/movie/cell key in display order |
| `state_show_membership` | `False` | show saved model-conditional component membership below timelines (true/false) |
| `state_display_order` | `None` | comma-separated order containing every accepted saved state ID |
| `state_display_names` | `{}` | JSON object mapping accepted state IDs to display labels |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
