# All measured cell traces

Each measured cell keeps its original clock. The default is total light with the background removed, as a three-frame mean, tested for a rhythm with Circadian Workbench's settings.

![Synthetic example of all measured cell traces](images/all_cell_trace_grid.webp)

[Open the full image](images/all_cell_trace_grid.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("all_cell_trace_grid")
draw(
    'all_cell_trace_grid', run,
    stem='parity_A1',
    metrics=['corrected_mean'],
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Choose cells, stretch and readings

These options are off unless you ask for them.

```python
draw('all_cell_trace_grid', run, stem='parity_A1', output_dir="figures", best_stretch='5 days')
draw('all_cell_trace_grid', run, stem='parity_A1', output_dir="figures", timepoints='2 h')
draw('all_cell_trace_grid', run, stem='parity_A1', output_dir="figures", cell_roi='My region.roi')
```

- `best_stretch` analyses only each cell's most rhythmic stretch. The stretch is picked for looking rhythmic, so the usual test calls more cells rhythmic. `{'days': 5, 'test': 'red_noise'}` allows for that.
- `timepoints` averages each cell every few hours. `{'every_hours': 4, 'method': 'nearest'}` takes single readings. Readings every 4 h cannot show periods under 8 h.
- `cell_roi` keeps the cells inside any region you draw in ImageJ. `{'file': 'My region.roi', 'keep': 'outside'}` keeps the others.

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="traces"` when its inputs are present. Available views include `traces`.

This plot fits the signal again. Changing fit settings can change the estimates.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['corrected_expanded_integrated_density_mean3']` | which measured columns the figure draws, comma separated; light also by name: total, total_as_drawn, total_size_removed, total_with_background, per_pixel |
| `cells` | `'all'` | which identities appear, comma separated, or how many longest-lived cells |
| `grid_rows` | `None` | rows in a cell grid; unset computes a compact grid |
| `grid_columns` | `None` | columns per cell grid |
| `trace_view` | `'detrended'` | trace values shown: raw or detrended |
| `trace_normalization` | `'minmax'` | Workbench normalization applied separately to each cell and measurement; none keeps original units |
| `trace_normalization_config` | `{}` | JSON object of Workbench normalization arguments |
| `trace_filter` | `None` | Optional input filtering: null retains the measurement default; {"method":"none"} uses raw samples; {"method":"median","window_points":3} applies a gap-aware median with an odd sample window. |
| `best_stretch` | `None` | Analyse and draw only the most rhythmic stretch of each cell: a length such as 5 days or 36 h, or a mapping with days or hours and Workbench stretch settings (test=red_noise allows for the choosing). None uses the whole recording. |
| `timepoints` | `None` | Read each trace every few hours instead of at every frame: a spacing such as 2 h, which averages all frames of each window, or a mapping with every_hours and Workbench settings (method=nearest takes one reading; first, window_minutes and tolerance_minutes place it; min_present is the share of its frames an average needs, default 0.5). None keeps every frame. |
| `cell_roi` | `None` | Keep only cells inside or outside any region you draw (an ROI): a path to an ImageJ .roi, RoiSet.zip or mask TIFF, or a mapping with file, keep (inside or outside), min_share (share of a cell's tracked frames with its centre inside, default 0.5) and name (what the figure calls the region, default ROI). The ROI must be in the measured recording's pixels. None keeps every cell. |
| `hour_ticks` | `12.0` | hours between ticks on a time axis; a factor or multiple of 24 |
| `time_guides_hours` | `None` | Vertical dashed lines every chosen positive interval in recording hours; blank disables guides. |
| `time_guides_offset_hours` | `0.0` | Recording-hour origin for optional vertical dashed time guides. |
| `period_testing` | `True` | run and show the per-cell period tests (true/false) |
| `fft_component_test` | `False` | Run the FFT-NLLS component test for cell-grid rhythm calls (off by default). It needs fit_method fft_nlls, an asymmetric least-squares or robust linear detrend and multiple_testing none. |
| `component_surrogates` | `199` | Number of four-hour block-residual surrogate traces used to test each fitted FFT component. |
| `component_block_hours` | `4.0` | Duration in hours of intact residual blocks shuffled by the FFT component test. |
| `component_seed` | `20260923` | Base random seed for the deterministic FFT component surrogate test. |
| `fit_method` | `None` | Single period estimator requested by estimate_period; independent of the periodogram used for a rhythmicity verdict. |
| `significance_method` | `None` | Significance test, selected separately from period estimation. |
| `period_config` | `{}` | Partial scientific settings. Omitted or None values use the shared installed defaults; invalid fresh values are rejected. Run describe_config for names, meanings, units, bounds and choices. Explicitly load old saved mappings with load_saved_settings to report compatibility conversions. |
| `period_min_hours` | `None` | Shortest candidate period in spectral and instantaneous-phase searches. |
| `period_max_hours` | `None` | Longest candidate period in spectral and instantaneous-phase searches. |
| `rhythmic_alpha` | `None` | Explicit threshold also supplied to rank tests and family correction. |
| `multiple_testing` | `'bh'` | correction across a family of rhythm tests: bh, bonferroni, sidak or none |
| `min_observations` | `24` | fewest measured timepoints required before a trace is tested |
| `min_cycles` | `3.0` | fewest observed cycles required to treat a detected period as well constrained |
| `detrend` | `None` | Baseline-removal method applied before extended period estimation. |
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
