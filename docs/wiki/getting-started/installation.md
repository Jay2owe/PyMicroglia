# Install PyMicroglia

Run this in a terminal such as PowerShell. Use the same Python environment when opening a notebook.

```powershell
python -m pip install PyMicroglia
```

The standard installation includes the desktop and browser interfaces, segmentation, cell measurements, rhythm analysis, figures and run records.

## Upgrade an environment that includes PyMicroglia

If you use PyMicroglia in this Python environment, upgrade the three packages together in a terminal. You can also use these commands after a warning that PyMicroglia requires an older version.

```powershell
python -m pip install --upgrade PyMicroglia Auto-Organotypic circadian-workbench
python -m pip check
```

The first command lets pip choose compatible versions together. Upgrading Workbench alone can leave an older PyMicroglia installed because PyMicroglia depends on Workbench. The second command checks the whole environment. Look for `No broken requirements found.` Restart any open notebook kernel or app before loading the updated packages.

If you use only Circadian Workbench, update it with `python -m pip install --upgrade circadian-workbench`. If another project needs older versions, keep it in a separate virtual environment.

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
