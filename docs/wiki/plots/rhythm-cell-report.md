# Selected cell rhythm evidence

Use this rhythms figure to inspect selected cell rhythm evidence across the selected data.

![Synthetic example of selected cell rhythm evidence](images/rhythm_cell_report.webp)

[Open the full image](images/rhythm_cell_report.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `screen_results.json`, `screen_families.json`, `screen_traces.json`, `screen_display.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("rhythm_cell_report")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "rhythm_cell_report"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'rhythm_cell_report', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="raw"` when its inputs are present. Available views include `raw`, `detrended`, `native`, `images`.

| Parameter | Default | What it changes |
|---|---|---|
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
| `report_measurements_per_page` | `4` | maximum significant measurements per cell report page |
| `grid_cells_per_page` | `12` | maximum cells per complete measurement grid page |
| `grid_columns` | `3` | columns per cell grid |
| `trace_view` | `'raw'` | trace values shown: raw or detrended |
| `images` | `3` | how many image tiles across the top; 0 for none |
| `image_hours` | `[]` | explicit hours for the image tiles, comma separated; beats --images |
| `image_filter` | `'none'` | display-only image denoising: auto-organotypic or none |
| `display_black_percentile` | `1.0` | percentile of the mean image mapped to the display floor |
| `display_white_percentile` | `99.0` | percentile of the image stack mapped to the display ceiling |
| `display_gamma` | `1.0` | display tone-curve exponent; below 1 lifts dim detail |
| `display_gain` | `1.0` | display-only multiplier for frame departures from their mean |
| `display_spatial_sigma` | `1.0` | display-only Gaussian smoothing width in pixels |
| `display_pool_px` | `4.0` | spatial pooling width for adaptive display denoising, in pixels |
| `display_sharpness` | `3.0` | sharpness of the adaptive display denoising transition |
| `display_noise_multiple` | `1.0` | noise-floor multiplier used by adaptive display denoising |
| `display_pad_frames` | `64` | mirrored frames at each end of adaptive display denoising |
