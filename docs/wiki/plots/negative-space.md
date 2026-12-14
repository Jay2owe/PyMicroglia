# Field coverage by occupancy source

Use this spatial figure to inspect field coverage by occupancy source across the selected data.

![Synthetic example of field coverage by occupancy source](images/negative_space.webp)

[Open the full image](images/negative_space.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`, `unclaimed` (optional), `raw` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("negative_space")
draw(
    'negative_space', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="coverage"` when its inputs are present. Available views include `coverage`, `composition`.

| Parameter | Default | What it changes |
|---|---|---|
| `coverage_view` | `'stages'` | coverage map shown: final or stages Choices include final, stages. |
| `stages` | `6` | number of evenly spaced recording stages |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
| `overlay` | `False` | Draw categorical outlines or occupancy colours over the recorded raw image. |
