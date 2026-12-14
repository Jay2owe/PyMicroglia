# API Reference

[Estimate a cell period and inspect its fitted waves](practice.md) with the offline practice data.

This page groups the public Python surface. Use the [action index](actions/README.md)
when you want to run a named analysis operation from the command line.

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

## Health and Discovery

| Object | Import | Purpose |
|---|---|---|
| `doctor` | `from pymicroglia import doctor` | Report the interpreter, package versions, optional features, action bindings, Fiji connection, and artefact store health. |
| `discover` | `from pymicroglia import discover` | Reconcile declared actions with importable implementations. |
| `describe` | `from pymicroglia import describe` | Return action summaries, parameters, defaults, units, and bindings. |
| `validate` | `from pymicroglia import validate` | Reject unknown actions or parameters before any work starts. |
| `pending` | `from pymicroglia import pending` | List actions whose implementation cannot be resolved. |

## Running Actions

| Object | Import | Purpose |
|---|---|---|
| `run_action` | `from pymicroglia import run_action` | Run a registered action and return its scientific result. |
| `run_recorded` | `from pymicroglia import run_recorded` | Run an action and return both the result and its run record. |
| `REGISTRY` | `from pymicroglia import REGISTRY` | Registry of declared public actions. |
| `ActionInvalid` | `from pymicroglia import ActionInvalid` | Raised for an unknown action or parameter. |
| `ActionPending` | `from pymicroglia import ActionPending` | Raised when a declared action has no importable target. |
| `ClaimRequired` | `from pymicroglia import ClaimRequired` | Raised when a conclusion-bearing run has no human-written claim. |

See [Using actions](actions/using-actions.md) for command-line and Python examples.

## Time-Lapse Pixels and Metadata

| Object | Import | Purpose |
|---|---|---|
| `open_series` | `from pymicroglia import open_series` | Open a TIFF or OME-TIFF lazily without decoding its pixels. |
| `Series` | `from pymicroglia import Series` | Lazy time/channel/y/x view with frame, window, crop, and registered access. |
| `Metadata` | `from pymicroglia import Metadata` | File-stated shape, axes, timestamps, scale, and channel names. |
| `ChannelMap` | `from pymicroglia import ChannelMap` | Assignment of dLuc, bright-field, structural, and other channels. |
| `assign_channels` | `from pymicroglia import assign_channels` | Apply an override, reuse a stored choice, or infer channel roles. |
| `Window` | `from pymicroglia import Window` | The continuous frame range selected for analysis. |
| `usable_window` | `from pymicroglia import usable_window` | Select a continuous time window without crossing acquisition gaps. |

## Results

| Object | Import | Purpose |
|---|---|---|
| `Recording` | `from pymicroglia import Recording` | Lazy view over every stored result for one recording. |
| `Batch` | `from pymicroglia import Batch` | Combined results from the recordings under one export folder. |

See [Recording and Batch](results/recording-and-batch.md).

## Artefact Store

Import the store as a module:

```python
from pymicroglia import store
```

| Function | Purpose |
|---|---|
| `store.fingerprint` | Identify a source using a sampled fingerprint without reading the entire stack. |
| `store.verify_source` | Compute and remember a full SHA-256 hash; this reads the whole file. |
| `store.put` | Write and index a permanent derived artefact. |
| `store.get` | Return an exact match for a stage, source, parameters, method version, and upstream artefacts. |
| `store.resolve` | Resolve one required upstream artefact and refuse ambiguity. |
| `store.explain` | Explain why an exact cache lookup missed. |
| `store.decision` | Store or retrieve a human choice keyed to the source. |
| `store.scan` | Index one results folder without recursively walking synced data. |
| `store.status` | Report store paths, capacity, and current contents. |

See [Artefact store](concepts/artefact-store.md).

## Parameter Documentation

| Object | Import | Purpose |
|---|---|---|
| `harvest` | `from pymicroglia import harvest` | Read a protocol parameter block without importing the script. |
| `harvest_many` | `from pymicroglia import harvest_many` | Merge parameter blocks from the files that make up one protocol. |
| `ParamBlock` | `from pymicroglia import ParamBlock` | Ordered collection of documented protocol parameters. |
| `ParamDoc` | `from pymicroglia import ParamDoc` | One parameter's public name, type, default, units, and explanation. |
| `parameter_name` | `from pymicroglia import parameter_name` | Convert a protocol constant to its public parameter name. |

## Pipelines

Pipelines live under `pymicroglia.pipelines` and expose a `run` function:

```python
from pymicroglia.pipelines import get

pipeline = get("dluc_single_cell")
manifest = pipeline.run(
    source=r"C:\path\to\recording.ome.tif",
    claim="test whether individual microglia retain circadian rhythms",
)
```

Use `pymicroglia.pipelines.describe()` to list the available pipelines and their
stage order. See the [pipeline index](pipelines/README.md).

## Tracked-cell analysis

- `pymicroglia.context`: packaged read-only topics, `read` and `search`.
- `pymicroglia.tracking`: accepted-track contracts and engine availability.
- `pymicroglia.measure`: configurations, module declarations and measurement.
- `pymicroglia.states.states` and `pymicroglia.clustering.cluster`: learning and replay.
- `pymicroglia.workbench`: the single statistical dependency gateway.
- `pymicroglia.visualisation.figures`: declarations and view availability.
- `pymicroglia.run_action`: all six workflow and figure actions by registered name.

## Linked cell review

The [independent cell dynamics methods](cell-dynamics.md) provide the numerical
analyses and their individual figure/video actions. Those are the reusable
package pathway. The optional HTML demonstration below is a display client.

`cell_review` exports one self-contained offline browser page from a
single-channel raw TIFF and its existing labelled masks. The shape-change
map, rotatable outline stack, animated cards and clickable recording barcode
share one cell selector and native-frame clock. Pinned cards compare cells;
clicking a trace or barcode patch selects a cell and frame everywhere.

```python
from pymicroglia.visualisation.cell_review import cell_review

result = cell_review(
    raw=r"C:\data\reporter.tif",
    labels=r"C:\data\saved_refined_labels.tif",
    output=r"C:\data\review_v2\reporter.html",
    source_frame_offset=2,  # labels[0] belongs to the third source frame
    frame_interval_h=0.5,
    display_lut="red",  # "gray" also supported
)
```

The same export is available through `run_action("cell_review", ...)`.
It creates the HTML page, a measurement CSV and a provenance JSON receipt.
Existing outputs require a new filename. All assets and source display frames
are embedded; no browser extension, server or network connection is needed.

Input masks may come from any reporter or refinement method. The review
preserves their recorded labels and missing observations. It never segments,
tracks, fills gaps, filters source images or changes accepted refinement
settings. Motion trails remain off. Display enlargement uses nearest pixels,
with a fixed recording-wide contrast range and scale bars in source pixels.

Total intensity is the sum of original pixels inside each saved mask. The
signal trace also shows the shared centred three-frame mean, requiring three
consecutive observed frames. Mask area is the number of occupied pixels.
Missing values are blank, including incomplete signal-mean windows; no period
test is rerun. Barcode colours can use each cell's own range or one recording
range. These are display tables, not a replacement for a measurement run.

Review frame labels start at one; CSV `frame` indices start at zero. The time
sculpture uses two spatial coordinates and observation time as height, never
tissue depth. Cell-centred mask comparisons remove whole-pixel translation,
not rotation or subpixel motion. Gain/loss colours describe pixels, not
biological growth or retraction.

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
