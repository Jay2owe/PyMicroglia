# Timing and separate consistency

Use this rhythms figure to inspect timing and separate consistency across the selected data.

![Synthetic example of timing and separate consistency](images/rhythm_timing_matrices.webp)

[Open the full image](images/rhythm_timing_matrices.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `screen_results.json`, `screen_traces.json`, `screen_display.json`, `agreement_summary.json`, `timing_pairs.json`, `timing_series.json`, `sample_summary.json`, `sample_units.json`, `sample_members.json`, `sample_families.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("rhythm_timing_matrices")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "rhythm_timing_matrices"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'rhythm_timing_matrices', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="offset"` when its inputs are present. Available views include `offset`, `within-cell`, `within-sample`, `across-samples`.

| Parameter | Default | What it changes |
|---|---|---|
| `overview_columns` | `8` | maximum measurements per overview page |
| `overview_rows` | `18` | maximum cells per overview matrix page; preserves all requested cells |
| `grid_cells_per_page` | `4` | maximum cells per complete measurement grid page |
| `trace_view` | `'raw'` | trace values shown: raw or detrended |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
