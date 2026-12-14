# Observed behavioural regime transitions against shuffled time

Use this behaviour figure to inspect observed behavioural regime transitions against shuffled time across the selected data.

![Synthetic example of observed behavioural regime transitions against shuffled time](images/regime_transitions.webp)

[Open the full image](images/regime_transitions.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `regime_transitions`, `regime_profiles`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("regime_transitions")
draw(
    'regime_transitions', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="matrix"` when its inputs are present. Available views include `matrix`, `null`, `dwell`.

| Parameter | Default | What it changes |
|---|---|---|
| `shuffles` | `200` | number of shuffled null replicates |
| `transition_normalisation` | `'row'` | matrix normalisation: row, column or none Choices include row, column, none. |
