# Explicit daily-profile amplitude and stability

Use this rhythms figure to inspect explicit daily-profile amplitude and stability across the selected data.

![Synthetic example of explicit daily-profile amplitude and stability](images/rhythm_strength.webp)

[Open the full image](images/rhythm_strength.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `rhythms`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("rhythm_strength")
draw(
    'rhythm_strength', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="strength"` when its inputs are present. Available views include `strength`, `stability`, `ranking`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `[]` | which measured columns the figure draws, comma separated; see its docstring |
| `bins` | `24` | how many bands a histogram panel divides its range into |
