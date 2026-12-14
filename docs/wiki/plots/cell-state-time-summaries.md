# Saved cell state time summaries

separate occupancy denominators, censored observed bouts, counts, probabilities and spacing-specific rates.

![Synthetic example of saved cell state time summaries](images/cell_state_time_summaries.webp)

[Open the full image](images/cell_state_time_summaries.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `summary_cell_statistics.json`, `summary_occupancy.json`, `summary_transitions.json`, `summary_bouts.json`, `summary_unit_inventory.json`, `summary_unit_metrics.json`, `summary_cell_metrics.json`, `summary_comparisons.json`, `summary_states.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("cell_state_time_summaries")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "cell_state_time_summaries"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'cell_state_time_summaries', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="occupancy"` when its inputs are present. Available views include `occupancy`, `switches`, `transitions`, `bouts`.

| Parameter | Default | What it changes |
|---|---|---|
| `state_summary_cells_per_page` | `20` | maximum cells per saved state time summary page |
| `state_summary_columns_per_page` | `6` | maximum states or state pairs per saved state matrix page |
| `state_summary_views` | `['occupancy', 'switch_rates', 'transitions', 'bouts', 'samples', 'contrasts']` | comma-separated saved state views: occupancy, switch_rates, transitions, bouts, samples, contrasts |
| `state_sample_questions_per_page` | `3` | maximum experimental-unit questions per saved state sample page |
| `state_contrasts_per_page` | `10` | maximum saved state condition contrasts per page |
| `state_display_order` | `None` | comma-separated order containing every accepted saved state ID |
| `state_display_names` | `{}` | JSON object mapping accepted state IDs to display labels |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
