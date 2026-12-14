# Rhythms across selected measurements

Use this rhythms figure to inspect rhythms across selected measurements across the selected data.

![Synthetic example of rhythms across selected measurements](images/metric_rhythm_matrix.webp)

[Open the full image](images/metric_rhythm_matrix.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("metric_rhythm_matrix")
draw(
    'metric_rhythm_matrix', run,
    stem='parity_A1',
    metrics=['area_px', 'corrected_mean', 'turnover_index'],
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="matrix"` when its inputs are present. Available views include `matrix`.

This plot fits the signal again. Changing fit settings can change the estimates.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['integrated_density_mean3', 'area_px', 'speed', 'reach_p95']` | which measured columns the figure draws, comma separated; see its docstring |
| `correction_scope` | `'matrix'` | multiple-testing family: every matrix cell together or each metric column separately |
| `order` | `['-rhythmic_fraction', 'period']` | row ordering used by a raster or ribbon |
| `matrix_lut` | `None` | colour map used for numeric values in a matrix |
| `column_label_rotation` | `0.0` | rotation of matrix column labels in degrees |
| `column_label_wrap` | `18` | maximum characters per matrix column-label line; 0 disables wrapping |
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
