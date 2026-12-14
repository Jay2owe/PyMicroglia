# Verified workspace shortcut

Use `workspace.overview` to read PyMicroglia's real native state. It is read-only. Existing action registries and the shared browser bridge perform the actual work; this shortcut does not replace scientific methods, confirmations or task ownership. Inspect existing jobs before starting another.

## Practice with synthetic data

Subtract a cell background in a Python script or a notebook code cell. This example runs offline and leaves your files unchanged.

```python
import pymicroglia as mg
from pymicroglia.tracing import trace_of

frames, cell, ring = mg.demo_data()
raw, corrected = trace_of(frames, cell, ring)
print(raw[0], corrected[0], corrected[12])
```

This two-day movie has 48 hourly frames. The cell mask selects a bright spot and the ring samples its background. The raw first value is 32. Subtracting the background of 7 gives 25, falling to 15 after 12 hours. Replace the frames and the two masks together when you use your own image sequence.

## Export recording and cell measurements

In Python, replace `exports` with the folder containing your completed recordings.

```python
from pymicroglia import Batch

batch = Batch("exports")
df = batch.to_dataframe()
print(df.head())
batch.to_csv("recordings.csv")
print(batch.stages)
```

The summary has one row per recording, with the recording name, experimental factors and scalar results. Column prefixes identify the measurement stage. To get individual cells when the cells stage is present, use `batch.to_dataframe(stage="cells")` and `batch.to_csv("cells.csv", stage="cells")`. Keep the recording identifier when grouping cells. The export reads stored results without repeating image processing.

Use the completed Python result when available. Check the installed version supports these methods before suggesting them. For a runner response use the documented action fields. Do not repeat a completed analysis just to export it.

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
