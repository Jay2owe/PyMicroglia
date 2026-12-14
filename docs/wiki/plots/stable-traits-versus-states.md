# Within-cell versus between-cell variability

Use this morphology figure to inspect within-cell versus between-cell variability across the selected data.

![Synthetic example of within-cell versus between-cell variability](images/stable_traits_versus_states.webp)

[Open the full image](images/stable_traits_versus_states.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `cell_summary`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("stable_traits_versus_states")
draw(
    'stable_traits_versus_states', run,
    stem='parity_A1',
    metrics=['area_px', 'turnover_index'],
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="ranking"` when its inputs are present. Available views include `ranking`.

| Parameter | Default | What it changes |
|---|---|---|
| `metrics` | `['area_px', 'integrated_density_mean3', 'skeleton_branches', 'solidity', 'ramification_index', 'turnover_index']` | which measured columns the figure draws, comma separated; see its docstring |
| `hues` | `[]` | colours for named groups, comma separated in the figure's displayed order |
