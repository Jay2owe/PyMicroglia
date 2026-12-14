# Pixel fate across selected windows

Use this spatial figure to inspect pixel fate across selected windows across the selected data.

![Synthetic example of pixel fate across selected windows](images/pixel_fate_flow.webp)

[Open the full image](images/pixel_fate_flow.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("pixel_fate_flow")
draw(
    'pixel_fate_flow', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="flow"` when its inputs are present. Available views include `flow`, `shares`, `sensitivity`.

| Parameter | Default | What it changes |
|---|---|---|
| `stages` | `8` | number of evenly spaced recording stages |
| `events` | `[]` | names for user-selected events, comma separated |
| `event_times` | `[]` | start time of each user-selected event window, in hours |
| `thresholds` | `[0.8, 0.2]` | core and transient cut-offs, comma separated |
| `cells` | `'4'` | which identities appear, comma separated, or how many longest-lived cells |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
