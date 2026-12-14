# Prepare the practice data

The [plot catalogue](README.md) uses a synthetic tracked movie, simulated groups and controlled examples of different cellular rhythms. No microscope connection is needed. These illustrations demonstrate display settings and do not establish biological effects.

For an example with no setup files, start with the [two-day practice movie](../api-reference.md#practice-with-synthetic-data). The full plot library also needs saved tracking and statistical results.

## Set up the full examples

Download the [example source and practice files](https://github.com/Jay2owe/PyMicroglia/archive/refs/heads/main.zip) and extract them. Open a terminal in the folder containing `practice_plots.py`. Install the plotting and simulation dependencies once.

```powershell
python -m pip install ".[all,test]"
```

## Draw a plot in Python

Start a notebook or script in that same folder. Copy the Python block from a plot page, for example [step sizes](step-size-distribution.md). The first call prepares the needed measurements. A workflow with several comparisons can take minutes. Open the image in the `figures` folder. Keep the accompanying tables if you want to check the values.

For your own saved data, replace the practice call with the path to your run. Use a matching recording or report page. A missing measurement cannot be recovered by changing plot settings.
