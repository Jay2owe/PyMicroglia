# Within-cell repeatability of a detected cycle

Use this rhythms figure to inspect within-cell repeatability of a detected cycle across the selected data.

![Synthetic example of within-cell repeatability of a detected cycle](images/second_verse.webp)

[Open the full image](images/second_verse.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `rhythms`, `rhythm_traces` (optional), `cell_frame` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("second_verse")
draw(
    'second_verse', run,
    stem='parity_A1',
    metrics='corrected_mean',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="profiles"` when its inputs are present. Available views include `profiles`, `peak_agreement`, `peak_shift`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `'integrated_density_mean3'` | which measured columns the figure draws, comma separated; see its docstring |
| `cells` | `'all'` | which identities appear, comma separated, or how many longest-lived cells |
| `bins` | `12` | how many bands a histogram panel divides its range into |
| `profile_bins` | `24` | how many equal positions a detected cycle is divided into for comparison |
| `min_coverage` | `0.8` | least share of a window a cell must be observed in before its windowed summary is drawn |
