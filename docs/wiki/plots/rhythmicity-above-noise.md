# Rhythm calls against a drift-matched noise floor

Use this rhythms figure to inspect rhythm calls against a drift-matched noise floor across the selected data.

![Synthetic example of rhythm calls against a drift-matched noise floor](images/rhythmicity_above_noise.webp)

[Open the full image](images/rhythmicity_above_noise.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `rhythms_null`, `rhythms_population`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("rhythmicity_above_noise")
draw(
    'rhythmicity_above_noise', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="floor"` when its inputs are present. Available views include `floor`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `()` | which measured columns the figure draws, comma separated; see its docstring |
