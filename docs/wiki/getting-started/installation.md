# Install PyMicroglia

Run this in a terminal such as PowerShell. Use the same Python environment when opening a notebook.

```powershell
python -m pip install PyMicroglia
```

The standard installation includes the desktop and browser interfaces, segmentation, cell measurements, rhythm analysis, figures and run records.

## Open the app

```powershell
pymicroglia ui
```

For a browser window use `pymicroglia ui --browser`. Continue with [the app guide](../app.md).

## Add the larger tools

For state models, learned masks, OpenCV registration and video encoding, install the full set instead. Trained mask weights are a separate input.

```powershell
python -m pip install "PyMicroglia[all]"
```

The smaller feature names remain valid for existing environments. [Try a practice movie in Python](../api-reference.md#practice-with-synthetic-data) or [check a recording in the terminal](first-analysis.md).
