# Detected cycle position and oscillation amplitude

Saved peaks are expressed within each cell's own detected period; they do not establish comparable timing or synchrony.

![Synthetic example of detected cycle position and oscillation amplitude](images/clock_face.webp)

[Open the full image](images/clock_face.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `rhythms`, `rhythm_methods` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("clock_face")
draw(
    'clock_face', run,
    stem='parity_A1',
    metrics='corrected_mean',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="dial"` when its inputs are present. Available views include `dial`, `rose`, `histogram`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'integrated_density_mean3'` | Saved fitted measurement to display. |
| `bins` | `12` | Number of histogram bins. |
