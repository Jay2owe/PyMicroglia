# Files, provenance and replay

Visible folders contain tables, figures and reports. Machine documents live in
the shared Auto-Organotypic workings folder, currently `.auto-organotypic`.
One shared `artefacts.json` ledger describes each output folder.
Keep ledgers with their files when copying or archiving results.

Scientific workflow tables use CSV with JSON-encoded cells, preserving nested
native diagnostics, exact numbers, empty text and missing values. Column types
live in the ledger. Read them with
`pymicroglia.pipelines._screening.read_table(path)`.
Verified fingerprints cover bytes and type contracts.

Completion documents hold each outcome once. Execution records reference those
outcomes and record each invocation. Legacy JSON tables and inline execution
records remain readable without rewriting. Figures bind exact completions and
reject altered evidence or selections. Report copies retain table contracts
and relative navigation.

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

