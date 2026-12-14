# Shared states, different cell histories

Saved state histories and period evidence; persistence simulations diagnose model persistence and are not biological rhythm p-values.

![Synthetic example of shared states, different cell histories](images/state_histories.webp)

[Open the full image](images/state_histories.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder.

Required inputs include `frame_states`, `transitions`, `rhythms` (optional), `persistence_null_summary` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("state_histories")
draw(
    'state_histories', run,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="history"` when its inputs are present. Available views include `history`, `period`, `switching`, `persistence`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `cells` | `6` | which identities appear, comma separated, or how many longest-lived cells |
