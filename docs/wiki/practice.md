# run_cell_period_pipeline() - Estimate a period from cell images

<!-- function: run_cell_period_pipeline -->

## Overview

Extract a cell signal, optionally subtract background, prepare the trace and estimate its period.

## Quick example

```python
import pymicroglia as mg

frames, cell, ring = mg.demo_data()
fit = mg.run_cell_period_pipeline(
    frames, cell, ring, hours=range(len(frames)),
    subtract_background=True, method="fft_nlls",
    detrend="linear", period_range=(20, 28),
)
print(fit.period_hours, fit.amplitude)
```

Expect about 23.99 hours and 4.99 intensity units.

## Syntax

```text
mg.run_cell_period_pipeline(frames, mask, ring, *, hours,
    subtract_background=True, method="fft_nlls", preset=None,
    period_range=(20, 28), bin_minutes=None, detrend="auto",
    detrend_options=None, normalize=None, normalize_options=None, output_csv=None)
```

## Parameters

| Inputs | How to choose them |
|---|---|
| `frames`, `mask`, `ring` | Time-ordered movie and matching cell and surrounding background masks. |
| `hours` | One elapsed time per frame in hours. The demo has 48 hourly frames. |
| `subtract_background` | True subtracts the surrounding mean from each cell mean. |
| `method`, `preset` | Estimator name and optional rule set. See below. |
| `period_range`, `bin_minutes` | Candidate cycle limits in hours and optional time bin width in minutes. |
| `detrend`, `detrend_options` | Keep estimator behaviour with `auto` or request a baseline such as `linear`. Pass a dictionary of method options as needed. |
| `normalize`, `normalize_options` | Leave unset for signal units. Use `zscore` for standard deviations. Additional options are a dictionary. |
| `output_csv` | Optional new output path. |

## Methods and presets

FFT-NLLS refines candidate frequencies using nonlinear least squares. Set `preset="biodare2_compatible"` to request BioDare2 rules. Explicit processing can alter the effective settings.

## Returns

`PeriodResult` from Circadian Workbench. Use the [complete result reference](period-results.md) for every field, the component table and diagnostics. A [saved imaging run](results/recording-and-batch.md) has separate recording and batch objects.

## Accessing results

```python
print(fit.status, fit.warnings)
print(fit.period_hours, fit.period_error_hours)
print(fit.phase_hours, fit.phase_reference, fit.amplitude)
print(fit.components.loc[fit.components["selected"]])
print(fit.processing_history, fit.model_detrend)
```

## Worked examples

Compare the first raw and background-corrected intensities. Expect 32 and 25, a difference of 7.

```python
from pymicroglia.tracing import trace_of
raw, corrected = trace_of(frames, cell, ring)
print(raw[0], corrected[0])
```

## Visualisation

```python
figure = fit.plot()
print(figure.save("cell-period.svg").files)
```

![Selected period of a synthetic cell](plots/images/practice-period.svg)

[Open the full-size figure](plots/images/practice-period.svg)

Read the duration in the Period (h) column. Check the estimated cycle against the 20 to 28 hour search window. Use `fit.plot(show_grid=True)` to add grid lines.

## Exporting results

```python
df = fit.to_dataframe()
fit.to_csv("cell.csv")
fit.components.to_csv("waves.csv", index=False)
```

## Interpretation

One fitted cell cannot establish population rhythmicity. Use a separate rhythmicity test with an instrumental control.

## Common problems

Confirm frame times are hours, supply nonempty masks and inspect warnings before treating a missing estimate as a result.

## Related functions

[Cell pipelines](pipelines/README.md) / [Inspect a trace](plots/cell-trace-card.md)
