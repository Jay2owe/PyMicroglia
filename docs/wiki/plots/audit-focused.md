# Focused saved method evidence

Use this audit figure to inspect focused saved method evidence across the selected data.

![Synthetic example of focused saved method evidence](images/audit_focused.webp)

[Open the full image](images/audit_focused.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `focus_results`, `focus_traces`, `focus_pairs`, `focus_selection`, `focus_confirmation`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("audit_focused")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "audit_focused"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'audit_focused', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="input"` when its inputs are present. Available views include `input`, `processed`, `native`, `diagnostics`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `[]` | which measured columns the figure draws, comma separated; see its docstring |
| `audit_candidates` | `[]` | saved complete candidate ids to display; empty includes all |
| `audit_case_ids` | `[]` | manual saved case ids, each including movie, cell and measurement |
| `audit_examples_per_reason` | `2` | focused examples per measurement and inspection reason |
| `audit_seed` | `0` | seed for deterministic display-only example ordering |
| `audit_page_size` | `2` | maximum displayed cell or stratum rows per page |
| `audit_page` | `1` | one-based page of the saved audit view |
