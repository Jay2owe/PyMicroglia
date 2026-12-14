# Saved method audit performance

Use this audit figure to inspect saved method audit performance across the selected data.

![Synthetic example of saved method audit performance](images/audit_performance.webp)

[Open the full image](images/audit_performance.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `audit_design`, `development`, `case_scores`, `assessments`, `real_results`, `stability`, `confirmation_scores`, `final_decisions`, `frozen_selection`, `confirmation_record`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("audit_performance")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "audit_performance"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'audit_performance', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="recovery"` when its inputs are present. Available views include `recovery`, `false_alarms`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `[]` | which measured columns the figure draws, comma separated; see its docstring |
| `audit_candidates` | `[]` | saved complete candidate ids to display; empty includes all |
| `audit_facet` | `'periods'` | saved benchmark stratum: periods, waveforms, noise, span_hours, source_profile_id or scenario |
| `audit_page_size` | `10` | maximum displayed cell or stratum rows per page |
| `audit_page` | `1` | one-based page of the saved audit view |
