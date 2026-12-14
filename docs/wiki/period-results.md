# Read a period result in Python

Use `fit` for one estimate and `comparison` for a table of methods. A period is the duration of a cycle. Phase locates its peak relative to a reference. Always check that reference before comparing times.

## Find an answer

```python
import circadian_workbench as cw

recording = cw.demo_data()
fit = recording.estimate_period("fft_nlls", preset="biodare2_compatible")
comparison = recording.compare_periods(["lomb", "fft_nlls"], preset="biodare2_compatible")
print(fit.period_hours)
print(comparison.to_dataframe()[["method", "period_hours", "status"]])
```

```text
fit (PeriodResult)
  .period_hours                     selected cycle
  .components                       DataFrame of waves
  .diagnostics                      method-specific settings and checks
  .data["estimate"]                 full estimate
comparison (Result)
  .tables["estimates"]              one row per method
  .data["estimates"][0]            first method's estimates
  .data["estimates"][0]["diagnostics"]
```

## One fit and the columns in a comparison

Each row of `comparison.to_dataframe()` describes one method on one recording. For instance, `fit.amplitude` gives one number and `comparison.to_dataframe()["amplitude"]` gives a column. A field unsupported by a method can be `None` or a missing table cell. Missing does not mean zero.

| Single fit | Meaning and table column |
|---|---|
| `fit.method`, `fit.status` | Method key and outcome. Read `fit.warnings` before interpreting failures. The table also has `recording` for the input and `label` for the display name. |
| `fit.period_hours`, `fit.period_error_hours` | Selected duration and method-reported uncertainty in hours. |
| `fit.phase_hours`, `fit.phase_error_hours` | Peak position and its uncertainty. Check `fit.phase_units` and `fit.phase_reference` first. |
| `fit.amplitude`, `fit.amplitude_error` | Fitted height from the wave centre to its peak and its error, in processed signal units. |
| `fit.rae`, `fit.goodness_of_fit` | Relative amplitude error and method-specific fit statistic. Check the definition before ranking fits. |
| `fit.p_value`, `fit.significant` | Probability under the test's null model and the method's decision when available. FFT-NLLS reports neither. |
| `fit.processing_history`, `fit.model_detrend` | Ordered processing steps and baseline removal inside the estimator. The table's `detrend` records the detrending choice. |
| `fit.diagnostics`, `fit.components` | Method details and a DataFrame of fitted waves. Methods without waves return an empty frame. |

## Inspect the fitted waves

```python
waves = fit.components
if not waves.empty:
    print(waves.loc[waves["selected"], ["period_hours", "amplitude", "phase_hours"]])
print(fit.diagnostics.get("settings_preset"))
print(fit.diagnostics.get("settings"))
print([step["action"] for step in fit.processing_history])
```

One row represents a fitted wave. `recording` identifies the input, `in_selection_band` flags eligible periods and `selected` marks the reported component. Period, phase, amplitude, their errors and `rae` refer to that wave. The `biodare_*` and `full_*` columns retain the two reported representations. Use `phase_mod_period_hours` for phase wrapped to one cycle and `phase_biodare_convention_hours` for the BioDare convention. `native_parameter_order` indexes `native_parameters` and both axes of `native_covariance`. Inspect the order before taking a covariance element.

## Inspect a comparison

```python
details = comparison.data
wave_fit = next(row for row in details["estimates"] if row["method"] == "fft_nlls")
print(wave_fit["diagnostics"].keys())
print(wave_fit["components"])
print(details["period_min_hours"], details["period_max_hours"])
print(details["methods_paragraph"])
```

The `estimates` list holds a dictionary per method with the numerical fields above, components and diagnostics. Select by name because order follows the request. `methods` lists the choices, `recording` describes the input and `fit_inputs` retains the fit inputs. `detrend`, `detrend_options`, `phase_reference` and `phase_units` record processing and timing conventions. `table` contains the tabular output. The methods paragraph describes the analysis.

## Shared attributes and methods

Use `result = fit` or `result = comparison` with these expressions.

| Access | What you get |
|---|---|
| `result.action`, `result.answer` | Operation name and human-readable answer. |
| `result.data` | Numerical payload. For one fit, keys are `recording`, `estimate` and `row`. |
| `result.table`, `result.tables["estimates"]` | Primary table representation and named pandas DataFrame. Check the frame's `attrs` for metadata. |
| `result.measurements` | Named scalar measurements. Inspect `fit.measurements["period_hours"]` through `.value`, `.unit`, `.status`, `.source`, `.context` and `.as_dict()`. The comparison uses rows instead. |
| `result.series` | Named series where available. These period examples have none. |
| `result.files`, `result.warnings` | Output references and cautions. Both can be empty. |
| `result.provenance`, `result.script` | Analysis context and replay code. |
| `result.raw`, `result.as_dict()`, `result.run_record` | Original response, dictionary representation and detached record of the completed call. |
| `result.to_dataframe()`, `result.to_csv("periods.csv")` | Work with the estimates in pandas or save them to a spreadsheet-readable file. |
| `result.show()`, `result.available_plots`, `result.plot()` | Display a result, list view names and create the default figure from completed values. |

## Inspect a figure

```python
figure = comparison.plot("compare_periods")
print(figure.definition)
print(figure.data)
print(figure.evidence)
saved = figure.save("periods.svg")
print(saved.files)
```

The definition describes the view, data contain the plotted values and evidence records supporting information. Use the returned paths to find the saved image and companion files.
