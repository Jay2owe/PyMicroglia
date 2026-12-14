# Similarity of saved cell state sequences

Use this behaviour figure to inspect similarity of saved cell state sequences across the selected data.

![Synthetic example of similarity of saved cell state sequences](images/regime_programmes.webp)

[Open the full image](images/regime_programmes.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `regime_profiles`, `sequence_distance`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("regime_programmes")
draw(
    'regime_programmes', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="similarity"` when its inputs are present. Available views include `similarity`, `tree`, `groups`.

| Parameter | Default | What it changes |
|---|---|---|
| `clusters` | `4` | number of sequence groups cut from a clustering tree |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
