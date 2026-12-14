# Cell coverage and motion across the tissue field

Use this spatial figure to inspect cell coverage and motion across the tissue field across the selected data.

![Synthetic example of cell coverage and motion across the tissue field](images/tissue_tectonics.webp)

[Open the full image](images/tissue_tectonics.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`, `owner_count.tif`, `frame_summary`, `cell_frame`, `history_merge_split_events` (optional).

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("tissue_tectonics")
draw(
    'tissue_tectonics', run,
    stem='parity_A1',
    reporter_metric='corrected_mean',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="first_coverage"` when its inputs are present. Available views include `first_coverage`, `cumulative_occupancy`, `unique_cells`, `speed`, `significant_period`, `splitting_events`.

This plot fits the signal again. Changing fit settings can change the estimates.

| Parameter | Default | What it changes |
|---|---|---|
| `map_summary` | `'median'` | how a per-frame metric becomes one value per cell: median, mean, minimum, maximum, first, or last |
| `map_assignment` | `'occupancy_weighted_mean'` | overlapping cell values: occupancy_weighted_mean (default), equal_mean, first, last, or most_frequent |
| `map_luts` | `[]` | colour map per canonical spatial panel, comma separated in panel order |
| `map_range` | `'robust'` | colour limits for each spatial metric: robust percentiles or the full observed range |
| `reporter_metric` | `'integrated_density_mean3'` | Reporter measurement used for tissue period maps; choose corrected_mean for an older saved run without the three-frame total column. |
| `underlay` | `[]` | Real channel images drawn beneath the map, comma separated: a recorded input name (raw) or name=path to a TIFF in label coordinates (brightfield=bf_mean.tif). A stack is averaged over the label movie's frames; several channels are combined. Empty draws no underlay. |
| `underlay_luts` | `[]` | colour map per underlay channel, comma separated in channel order; one value applies to all. Empty uses the house map for brightfield, phase, red, green, raw or bioluminescence. |
| `underlay_weights` | `[]` | brightness weight per underlay channel when several are combined, comma separated; empty weights each channel 1. Brightfield at 0.5 keeps fluorescence readable. |
| `underlay_alpha` | `0.6` | opacity of a pixel map over its channel underlay, above 0 and at most 1; cell markers stay opaque |
| `fit_method` | `None` | Single period estimator requested by estimate_period; independent of the periodogram used for a rhythmicity verdict. Choices include chi_square, ejtk, f, fft_nlls, fft_nlls_published, jtk, lomb, mesa, mfourfit, spectrum_resampling. |
| `significance_method` | `None` | Significance test, selected separately from period estimation. Choices include chi_square, ejtk, f, jtk, lomb. |
| `period_config` | `{}` | Partial scientific settings. Omitted or None values use the shared installed defaults; invalid fresh values are rejected. Run describe_config for names, meanings, units, bounds and choices. Explicitly load old saved mappings with load_saved_settings to report compatibility conversions. |
| `period_min_hours` | `2.0` | Shortest candidate period in spectral and instantaneous-phase searches. |
| `period_max_hours` | `48.0` | Longest candidate period in spectral and instantaneous-phase searches. |
| `rhythmic_alpha` | `0.05` | Explicit threshold also supplied to rank tests and family correction. |
| `multiple_testing` | `'none'` | correction across a family of rhythm tests: bh, bonferroni, sidak or none |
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
