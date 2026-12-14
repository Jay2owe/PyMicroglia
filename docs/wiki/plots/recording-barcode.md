# Saved cell measurements across native frames

Use this review figure to inspect saved cell measurements across native frames across the selected data.

![Synthetic example of saved cell measurements across native frames](images/recording_barcode.webp)

[Open the full image](images/recording_barcode.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`, `raw`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("recording_barcode")
draw(
    'recording_barcode', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="barcode"` when its inputs are present. Available views include `barcode`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `reporter_metric` | `'integrated_density_mean3'` | Reporter measurement used for tissue period maps; choose corrected_mean for an older saved run without the three-frame total column. |
| `barcode_scale` | `'cell'` | cell scales colours within each saved identity; recording uses one range for all identities. Missing values remain blank. |
