# Cell image and measurement report card

Use this review figure to inspect cell image and measurement report card across the selected data.

![Synthetic example of cell image and measurement report card](images/cell_report_card.webp)

[Open the full image](images/cell_report_card.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `rhythms`, `labels`, `raw`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_report_card")
draw(
    'cell_report_card', run,
    stem='parity_A1',
    metrics=['corrected_mean', 'area_px', 'turnover_index'],
    identity=1,
    images=0,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="tiles"` when its inputs are present. Available views include `tiles`, `traces`.

This plot fits the signal again. Changing fit settings can change the estimates.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `identity` | `44` | which cell to draw |
| `metrics` | `['integrated_density_mean3', 'area_px', 'turnover_index']` | which measured columns the figure draws, comma separated; see its docstring |
| `images` | `10` | how many image tiles across the top; 0 for none |
| `image_hours` | `[]` | explicit hours for the image tiles, comma separated; beats --images |
| `cell_lut` | `'dluc_purple'` | colour map for cell images, e.g. dluc_purple, magma, gray |
| `image_filter` | `'auto-organotypic'` | display-only image denoising: auto-organotypic or none |
| `display_black_percentile` | `50.0` | percentile of the mean image mapped to the display floor |
| `display_white_percentile` | `99.8` | percentile of the image stack mapped to the display ceiling |
| `display_range_scope` | `'stack'` | frames used to choose the shared image display range |
| `display_gamma` | `0.7` | display tone-curve exponent; below 1 lifts dim detail |
| `display_gain` | `6.0` | display-only multiplier for frame departures from their mean |
| `display_spatial_sigma` | `1.0` | display-only Gaussian smoothing width in pixels |
| `display_pool_px` | `4.0` | spatial pooling width for adaptive display denoising, in pixels |
| `display_sharpness` | `3.0` | sharpness of the adaptive display denoising transition |
| `display_noise_multiple` | `1.0` | noise-floor multiplier used by adaptive display denoising |
| `display_pad_frames` | `64` | mirrored frames at each end of adaptive display denoising |
| `trace_luts` | `[]` | colour or colour map per trace, comma separated, matched to --metrics |
| `trace_layout` | `'stack'` | trace arrangement: stack or overlay |
| `trace_view` | `'raw'` | trace values shown: raw or detrended |
| `outline` | `'outline'` | colour of the outline drawn over each image tile |
| `fit` | `''` | which traces carry the fitted curve: a metric list, all, or empty for none |
| `descriptive_cosinor` | `False` | Draw an explicitly requested descriptive cosine at the selected estimated period; it supplies no rhythm verdict. |
| `hour_ticks` | `None` | hours between ticks on a time axis; a factor or multiple of 24 |
| `fit_method` | `None` | Single period estimator requested by estimate_period; independent of the periodogram used for a rhythmicity verdict. Choices include chi_square, ejtk, f, fft_nlls, fft_nlls_published, jtk, lomb, mesa, mfourfit, spectrum_resampling. |
| `significance_method` | `None` | Significance test, selected separately from period estimation. Choices include chi_square, ejtk, f, jtk, lomb. |
| `period_config` | `{}` | Partial scientific settings. Omitted or None values use the shared installed defaults; invalid fresh values are rejected. Run describe_config for names, meanings, units, bounds and choices. Explicitly load old saved mappings with load_saved_settings to report compatibility conversions. |
| `period_min_hours` | `2.0` | Shortest candidate period in spectral and instantaneous-phase searches. |
| `period_max_hours` | `48.0` | Longest candidate period in spectral and instantaneous-phase searches. |
| `rhythmic_alpha` | `0.05` | Explicit threshold also supplied to rank tests and family correction. |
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
