# Whole-slice light, cells added together

The light of one recording's tracked cells added together, as a bulk sample would. The top trace scales every cell first, so each counts equally. The bottom trace adds the light as measured, so bright cells count more.

![Synthetic example of whole-slice light](images/whole_slice_trace.webp)

[Open the full image](images/whole_slice_trace.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("whole_slice_trace")
draw(
    'whole_slice_trace', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

Add `cell_roi='My region.roi'` to use only the cells inside a region you drew in ImageJ.

## Read the result

Neither trace is divided by the number of cells, and a cell adds nothing while it is not tracked. Losing or gaining cells therefore also moves the trace. `cells.csv` lists each cell and why any was left out of the scaled trace.

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="scaled"` or `view="total"`.

| Parameter | Default | What it changes |
|---|---|---|
| `reporter_metric` | `'corrected_expanded_integrated_density'` | Reporter measurement: a light measure by name (total, total_as_drawn, total_size_removed, total_with_background, per_pixel) or a saved column. |
| `cells` | `'all'` | which identities appear, comma separated, or how many longest-lived cells |
| `cell_roi` | `None` | Keep only cells inside or outside any region you draw (an ROI): a path to an ImageJ .roi, RoiSet.zip or mask TIFF, or a mapping with file, keep (inside or outside), min_share (share of a cell's tracked frames with its centre inside, default 0.5) and name (what the figure calls the region, default ROI). The ROI must be in the measured recording's pixels. None keeps every cell. |
| `timepoints` | `'2 h'` | Read each trace every few hours instead of at every frame: a spacing such as 2 h, which averages all frames of each window, or a mapping with every_hours and Workbench settings (method=nearest takes one reading; first, window_minutes and tolerance_minutes place it; min_present is the share of its frames an average needs, default 0.5). None keeps every frame. |
| `min_tracked_hours` | `72.0` | Shortest total time a cell must be tracked to be scaled and added; shorter cells still count in the total light. |
| `min_readings` | `12` | Fewest readings a cell needs to be scaled and added. |
| `trace_normalization` | `'zscore'` | Workbench normalization applied separately to each cell and measurement; none keeps original units |
| `trace_normalization_config` | `{'standard_deviation_ddof': 1}` | JSON object of Workbench normalization arguments |
| `hour_ticks` | `24.0` | hours between ticks on a time axis; a factor or multiple of 24 |
| `detrend` | `'asls'` | Baseline-removal method applied before extended period estimation. |
| `detrend_window_hours` | `None` | Biological-time window for local baseline removal before period estimation; not a period search bound. |
| `detrend_polynomial_degree` | `None` | Polynomial degree used when period detrending is polynomial. |
| `detrend_min_valid_fraction` | `None` | Minimum valid fraction required inside a detrending window. |
| `detrend_bandwidth_hours` | `None` | Kernel bandwidth used by kernel baseline detrending. |
| `detrend_low_cut_hours` | `None` | Longest period retained by frequency-filter detrending. |
| `detrend_high_cut_hours` | `None` | Shortest period retained by frequency-filter detrending. |
| `detrend_filter_order` | `None` | Digital-filter order used by frequency-filter detrending. |
| `detrend_lowess_fraction` | `None` | Finite-record fraction used by each LOWESS local fit; null derives it from the detrending window. |
| `detrend_lowess_iterations` | `None` | Robust residual-reweighting passes used by LOWESS detrending. |
| `detrend_asls_smoothness` | `None` | Second-difference smoothness penalty used by asymmetric least-squares detrending. |
| `detrend_asls_asymmetry` | `None` | Weight given to points above an asymmetric least-squares baseline. |
| `detrend_asls_iterations` | `None` | Reweighting passes used by asymmetric least-squares detrending. |
