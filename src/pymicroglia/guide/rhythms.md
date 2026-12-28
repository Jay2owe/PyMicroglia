# Unknown microglial rhythms

## Optional simulation-based rhythm test

`pymicroglia.test_simulation_rhythm` is an opt-in action using single-plane
recorded pixels and saved detected identity outlines. Supply `outlines` and
the actual `times_h`, or an explicitly measured `interval_hours`. Pixels and
outlines must already be aligned in space and time. The existing measured
instrumental-control gate applies. This action leaves standard rhythm analyses
unchanged and does not rerun tracking.

The test sums recorded light inside each outline and removes a neighbour-excluded
local background. It predicts each outline's response to constant emission,
then fits candidate emission periods through that response. One spatial
light-distribution rule and Gaussian blur width are selected from all eligible
unchanged cell/channel traces and fixed across the recording. Period, phase,
amplitude, emission drift and remaining background are fitted individually.

`processing` accepts `none`, `asls`, `mean3`, `asls_mean3`, or a list of them.
Shared optics are selected before preprocessing. `selection="fixed"` uses the
requested `pattern` and `blur_pixels` for the entire recording. `options`
controls the period grid/refinement, residual blocks, surrogate count, seed,
minimum cycles and alpha. These optical conditions are hypotheses, not
microscope calibration or verified anatomy.

Results retain the shared conditions, each period and conditional p-value,
the predicted recorded-light curve, and the model-scaled emission estimate.
The prediction is the camera readout, not the underlying emission. Missing
outlines stay gaps. Default significance uses 199 four-hour residual-block
permutations with shared optics fixed; it is exploratory, unadjusted and does
not account for selecting conditions from the same data. Below two observed
cycles or five blocks, significance remains unavailable. No known biological
input or RNA transcription trace is inferred.

With `output_dir`, the action saves `simulation_rhythm_results.csv` and
`simulation_rhythm_traces.csv`, with metadata in the existing hidden metadata
folder. All numerical fitting is provided by the public Circadian Workbench
optical-rhythm module; the package does not import development scripts.

```python
import pymicroglia as pm

result = pm.test_simulation_rhythm(
    "recording.tif",
    outlines="detected_identity_masks.tif",
    interval_hours=0.5,
    control=measured_instrumental_control,
    processing=["none", "asls_mean3"],
    output_dir="simulation_rhythm",
)
```

## Rhythm against slow drift

Light from a long-lived reporter wanders over a day or so even in a cell with no
clock, and tests that expect independent noise can read the wandering as a
rhythm. `significance_method='drift'` in a cell grid or period recipe, or
`primary_rhythm_test='drift'` in the `rhythms` module, runs Circadian
Workbench's test for a wave beyond that wandering. It is an option; the default
test is unchanged.

```python
all_cell_trace_grid(run, stem=recording, metrics=['total'],
                    fit_method='fft_nlls', significance_method='drift',
                    multiple_testing='none', rhythmic_alpha=0.05)
```

It learns the wandering from every cell of the recording, also when the figure
draws a few, so a cell's p-value depends on the recording's other cells. It
averages single frames into two-hour blocks and does not use the three-frame
mean or the detrending. The period still comes from `fit_method`. Any `drift_...`
Workbench setting goes in `period_config`. Figures that test one trace at a time
say so and ask for another test. It needs a Circadian Workbench with
`rhythmicity(method='drift')`.

On simulated cells with no rhythm it called 4% rhythmic at p < 0.05, where
Lomb-Scargle called 96 to 100%, and it found 84 to 85% of rhythmic cells. Weak
rhythms are missed.

## The most rhythmic days of each cell

`best_stretch` analyses and draws only the stretch of each cell that looks most
rhythmic. Any length works: `'5 days'`, `'36 h'`, or a mapping. It is off unless
you ask for it.

```python
all_cell_trace_grid(run, stem=recording, best_stretch='5 days')
```

Every start frame is tried, and the stretch a 20-30 h cosine fits best is kept.
A stretch needs 80% of its frames, so a cell tracked for only part of the
recording can still be used. The baseline is removed over the whole recording
first. Each panel says where its stretch starts, and `statistics.csv` holds the
start, end and fit.

The stretch is picked for looking rhythmic, and the usual test does not know
that, so it calls more cells rhythmic than a test of whole recordings. For a
p-value that allows for the picking, repeat the search on noise:

```python
all_cell_trace_grid(run, stem=recording, best_stretch={'days': 5, 'test': 'red_noise'})
```

Other settings of the mapping are `period_min_hours`, `period_max_hours`,
`min_present` and `surrogates`. Peak times cannot be compared between cells,
because each cell's hours start at its own stretch.

## Readings every few hours

`timepoints` reads each trace every few hours, the way tissue is collected for
RNA. It is off in the trace grid unless you ask for it.

```python
all_cell_trace_grid(run, stem=recording, timepoints='2 h')
all_cell_trace_grid(run, stem=recording, timepoints={'every_hours': 4, 'method': 'nearest'})
```

A length alone averages all the frames of each window, and needs half of them
(`min_present`). `method: 'nearest'` takes one reading instead. The mapping also
takes `first`, `window_minutes` and `tolerance_minutes`. Averages are made from
single frames, not from the three-frame mean, and are timed at the middle of the
frames they use.

The baseline is removed after sampling and stays as stiff per hour as it is on
every frame. Gaps are bridged only to fit it, and stay blank. Readings every 4 h
cannot show periods under 8 h, so a shorter `period_min_hours` is refused. The
slow-drift test reads every frame, so it cannot be combined with `timepoints`.

## Cells inside or outside an ROI

`cell_roi` keeps the cells inside or outside any region you draw, in the trace
grid and in the whole-slice trace.

```python
all_cell_trace_grid(run, stem=recording, cell_roi='My region.roi')
all_cell_trace_grid(run, stem=recording,
                    cell_roi={'file': 'My region.roi', 'keep': 'outside', 'name': 'SCN'})
```

The ROI is an ImageJ `.roi`, a `RoiSet.zip` (every shape in it counts) or a
mask TIFF, drawn in the measured recording's pixels. A cell is inside when its
centre is inside for at least `min_share` of the frames it is tracked, half
unless set. `name` is what the figure calls the region, "ROI" unless set.
`statistics.csv` gives each cell's share inside.

## One trace for the whole slice

`whole_slice_trace` adds the tracked cells of one recording together, as a bulk
sample would.

```python
whole_slice_trace(run, stem=recording, cell_roi='My region.roi')
```

- **Scaled:** each cell loses its own baseline, is scaled to mean 0 and standard
  deviation 1, and is then added. Every cell counts equally. Cells tracked for
  under 72 h (`min_tracked_hours`) are left out.
- **Total:** the light of every cell is added, then one baseline is removed.
  Bright cells count more.

Neither is divided by the number of cells. A cell adds nothing while it is not
tracked, so losing or gaining cells also moves the total. It uses 2 h averages of
the whole recording; `timepoints=None` keeps every frame. `cells.csv` lists each
cell and why any was left out, and `cell_parts.csv` holds each cell's part.

## Period search

Different cells and measurements can have short, approximately daily, long,
multiple or undetectable rhythms. A period search range is an analysis setting,
not evidence of one shared tissue clock.

A measured run also names each period in `best_period_class`: circadian-like from
18 to 30 h, ultradian below and infradian above, however wide the search. Set
`circadian_band_hours` for another range. The name never changes the test or its
p-value.

`period_estimation_method` supplies period and fit diagnostics.
`primary_rhythm_test` supplies significance. Choose them separately from live
Circadian Workbench methods. All calculations cross `pymicroglia.workbench`;
a local estimator or fallback never replaces the requested method.

Fresh-fit figures expose estimator, significance test, `period_config`,
search bounds, every detrending control, alpha, multiple-testing correction,
minimum observations and minimum cycles. Defaults are 18–30 hours, alpha 0.01,
24 observations and three observed cycles. Unset methods and detrending inherit
the run's rhythm settings. Saved-result figures retain the recorded methods,
Workbench version and settings without silently refitting.

Fit quality, rhythmicity, period support and data sufficiency are separate.
Unresolved is not arrhythmic. Daily measures require an explicitly justified
daily question and recorded opt-in. Phase comparison needs supported compatible
periods; converting to cycle fractions establishes no synchrony.
Tissue period maps summarize contributing cells with occupancy-time-weighted
averaging by default; they do not detect a rhythm at each pixel.

In the workbench, **Dashed rhythm fit** is an optional trace overlay, off by
default. Enable it in Measurement trace settings or the All cell traces
toolbar; the setting is shared by the selected cell, nearby cells and grid,
and restored with the workspace. Solid lines remain measured values.

For saved FFT-NLLS results, dashed lines evaluate the original complete
multi-component model and restore its analysis baseline to the original
measurement units. The selected metric chooses its own model. Display
smoothing does not refit or retest it. Curves retain the original clock,
missing samples and fit boundaries. Unanalysed cells or estimators without
saved model parameters show no substitute curve. The read-only
`/api/exploration/rhythm-fits` endpoint supplies the same overlay values.

In **All cell traces**, **Compare cells** selects the identities to show.
**Layout** switches between the complete grid, **Overlay cells**, and
**Stack cells**. Stacks align the time axes; overlays distinguish each series
by colour. Clicking a trace moves the shared time cursor. In a stack, it also
selects that cell. In an overlay, clicking a measured curve or its legend
selects that identity. Clicking empty space moves time without changing the
selected cell. The default remains the complete grid.

In **Measurement trace → Settings**, tick **Extra measurements** and choose
**Stack** or **Overlay**. These choices apply to the selected cell, nearby
cells and the all-cell view. Total light and mean light can be shown together.
**Overlay scale** offers original units or **Each trace 0–1**. The latter
uses each measured trace's minimum and maximum, applying the same conversion
to its saved fit; it never changes saved measurements or model parameters.
Constant traces appear at 0.5 and missing observations remain missing.
An asterisk identifies each series with a significant saved rhythm. These
display choices are remembered with the recording.

The workbench's top **Method** selector swaps the period estimator and its
rhythmicity test together. **Detrending** sits alongside it; **Advanced**
exposes the separate estimator and test, period bounds, sample/cycle limits,
significance threshold and multiple-testing correction. Method choices come
from the installed Circadian Workbench's public registry.

**Shown results** names the method, detrending and period search used for the
stored analysis. Changing controls creates **Pending** settings; it does not
reclassify cells or replace plots. **Apply rhythm settings** runs the selected
measurements for all cells; **Use shown settings** restores the saved recipe
without running anything. Pending choices survive a reload.

The accepted Fourier component test requires robust linear detrending with
no multiple-testing correction. Its shortcut explicitly selects those
requirements. Choosing another baseline preserves that baseline and switches
to the labelled FFT–NLLS plus Lomb–Scargle test instead; the pending notice
names the change. No estimator or significance test is silently substituted
by the scientific backend.

The **Extra measurements** picker and measurement **Stack / Overlay** selector
also appear directly above the all-cell traces. They share their settings
with the selected and nearby cells. These display controls are separate from
the measurements selected for rhythm analysis.

## Estimate a period from cell images

Run this in a Python script or notebook. Omit `output_csv` to work in memory. Choose a new filename for each run.

```python
import pymicroglia as mg

frames, cell, ring = mg.demo_data()
fit = mg.run_cell_period_pipeline(
    frames, cell, ring, hours=range(len(frames)),
    subtract_background=True, method="fft_nlls",
    detrend="linear", period_range=(20, 28),
    output_csv="cell.csv",
)
print(fit.period_hours, fit.amplitude)
df = fit.to_dataframe()
```

For each frame the pipeline subtracts the mean of the surrounding ring from the cell mean. It removes a straight-line trend and fits a cycle between 20 and 28 hours. Expect about 24 hours. The example has one frame per hour. For your own images pass the actual elapsed hours, one per frame.

This example needs Circadian Workbench with run_period_pipeline. FFT-NLLS uses a frequency scan followed by a nonlinear least-squares fit. Add `normalize="zscore"` to express amplitude in standard deviations. Inspect `fit.processing_history` for preprocessing and `fit.model_detrend` for trend removal during fitting. A fitted period alone cannot establish rhythmicity. Use `rhythm.test_rhythm` with an instrumental control for that question.


### Use the BioDare2-compatible fit

For the `test_rhythm` action, set `period_method="fft_nlls"` and
`preset="biodare2_compatible"`. The preset controls how the curve is fitted.
The separate significance test still needs your instrumental control.
