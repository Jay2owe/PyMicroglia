# Reporter-to-shape timing across the tissue

Spatial summaries of accepted tracked cells; these maps do not establish synchrony, propagation or communication.

![Synthetic example of reporter-to-shape timing across the tissue](images/reporter_shape_timing.webp)

[Open the full image](images/reporter_shape_timing.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`, `sholl` (optional), `labels`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("reporter_shape_timing")
draw(
    'reporter_shape_timing', run,
    stem='parity_A1',
    reference_metric='corrected_mean',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="timing"` when its inputs are present. Available views include `timing`.

This plot fits the signal again. Changing fit settings can change the estimates.

| Parameter | Default | What it changes |
|---|---|---|
| `spatial_metric` | `'radial_occupancy'` | numeric metric mapped through space; radial_occupancy is a derived shortcut |
| `detrend` | `None` | Baseline-removal method applied before extended period estimation. |
| `detrend_window_hours` | `None` | Biological-time window for local baseline removal before period estimation; not a period search bound. |
| `spatial_centre` | `'soma'` | position and optional displacement use soma or centroid |
| `spatial_panel_inches` | `6.0` | minimum width of each spatial panel in inches |
| `spatial_point_size` | `150.0` | area of a cell-position marker in points squared |
| `spatial_annotate` | `False` | label cell-position markers with their identities |
| `spatial_cmap` | `None` | colour map for the selected spatial values |
| `period_tolerance` | `0.1` | largest relative period difference for a timing comparison |
| `timing_reference_hour` | `None` | recording hour at which relative phase is compared |
| `annulus_support` | `0.5` | smallest observable fraction of every radial annulus required for a frame |
| `scaling` | `'cell'` | which ring width to read: cell or global |
| `max_inferred_fraction` | `1.0` | exclude cell-frame metrics above this tracker-reconstructed pixel fraction |
| `fit_method` | `None` | Single period estimator requested by estimate_period; independent of the periodogram used for a rhythmicity verdict. |
| `significance_method` | `None` | Significance test, selected separately from period estimation. |
| `period_config` | `{}` | Partial scientific settings. Omitted or None values use the shared installed defaults; invalid fresh values are rejected. Run describe_config for names, meanings, units, bounds and choices. Explicitly load old saved mappings with load_saved_settings to report compatibility conversions. |
| `period_min_hours` | `2.0` | Shortest candidate period in spectral and instantaneous-phase searches. |
| `period_max_hours` | `48.0` | Longest candidate period in spectral and instantaneous-phase searches. |
| `multiple_testing` | `'bh'` | correction across a family of rhythm tests: bh, bonferroni, sidak or none |
| `rhythmic_alpha` | `0.05` | Explicit threshold also supplied to rank tests and family correction. |
| `min_cycles` | `3.0` | fewest observed cycles required to treat a detected period as well constrained |
| `min_observations` | `24` | fewest measured timepoints required before a trace is tested |
| `reference_metric` | `'integrated_density_mean3'` | Second measured column from the same cell, required for channel comparison, coupling and wavelet coherence. |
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
