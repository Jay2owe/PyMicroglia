# Cell grid

Selected cells retain their native clocks, explicit preprocessing and per-cell results.

![Synthetic example of cell grid](images/cell_grid.webp)

[Open the full image](images/cell_grid.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_frame`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("cell_grid")
draw(
    'cell_grid', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="analyses"` when its inputs are present. Available views include `analyses`.

This plot fits the signal again. Changing fit settings can change the estimates.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['integrated_density']` | which measured columns the figure draws, comma separated; see its docstring |
| `cells` | `'all'` | which identities appear, comma separated, or how many longest-lived cells |
| `preprocessing` | `{'mean_frames': 3, 'detrend': 'asymmetric_least_squares'}` | Explicit per-cell input recipe: mean_frames (odd consecutive native frames), detrend (Workbench method), and optional detrend_options. Choose a raw measurement to apply a frame mean. |
| `grid_rows` | `None` | rows in a cell grid; unset computes a compact grid |
| `grid_columns` | `None` | columns per cell grid |
| `analysis` | `'trace'` | Circadian Workbench analysis and plot to draw separately for each selected cell and measurement. Choices come from its live UI and scientific plot catalogue. Choices include trace, actogram/actogram, autocorrelation/autocorrelation, bouts/bout_lengths, bouts/interbout_serial, channel_comparison/channel_comparison, compare_periods/compare_periods, compare_periods/fft_nlls_components, compare_periods/mesa_spectrum, cosinor/cosinor, coupling/coupling, daily_measures/daily_timing, damped_fit/damped_fit, denoise/denoise, detrend/processed_trace, fft/fft_spectrum, food_anticipation/food_anticipation, instantaneous_phase/instantaneous_phase, masking/masking, normalize/processed_trace, peak_aligned_profile/peak_aligned_profile, periodograms/periodograms, phase_angle/phase_angle, profile/activity_profile, reentrainment/reentrainment, rhythmicity/rhythmicity, sleep/sleep, splitting/splitting, time_series/time_series, ultradian/ultradian, wavelet/wavelet, wavelet/wavelet_average, wavelet/wavelet_phase, wavelet/wavelet_amplitude, wavelet_coherence/cross_wavelet, wavelet_coherence/wavelet_coherence, wavelet_coherence/wavelet_phase_difference, wavelet_coherence/cross_wavelet_average, wavelet_coherence/wavelet_coherence_average, wavelet_phases/selected_wavelet_phases, wavelet_reconstruct/wavelet_reconstruction, wavelet_reconstruct/wavelet_components, wavelet_spectrum/wavelet, wavelet_spectrum/wavelet_average, wavelet_spectrum/wavelet_phase, wavelet_spectrum/wavelet_amplitude. |
| `grid_presentation` | `{}` | Compose completed traces and analyses using compatible overlays, labelled stacked lanes or separate panels; select trace layers and appearance without changing scientific inputs. |
| `analysis_views` | `None` | Optional declared action/view keys to compare for each cell; wavelet power, phase and amplitude reuse one spectrum per cell. None draws the selected analysis only. |
| `reference_metric` | `None` | Second measured column from the same cell, required for channel comparison, coupling and wavelet coherence. |
| `analysis_settings` | `{}` | Partial Circadian Workbench recording settings, using its exact public names; for example period_min_hours, period_max_hours or period_detrend. Numeric wavelets use analysis_parameters instead. |
| `analysis_parameters` | `{}` | Selected Workbench action parameters; for numeric wavelets use {"wavelet_options":{"period_min_hours":2,"period_max_hours":48}}. Extra experiment-specific inputs such as pulse_start and pulse_hours belong here. |
| `analysis_display` | `{}` | Workbench plot appearance settings such as theme, text_scale, colours or show_grid; changes drawing only. |
