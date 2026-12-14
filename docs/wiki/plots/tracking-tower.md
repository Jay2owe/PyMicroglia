# Saved identities followed through stacked snapshot planes

Acquired snapshots linked by measured native-frame positions of every saved identity; paths break at missing masks. Perimeter surfaces illustrate shape continuity, not membrane motion; this is not a tracking accuracy verdict.

![Synthetic example of saved identities followed through stacked snapshot planes](images/tracking_tower.webp)

[Open the full image](images/tracking_tower.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your saved run folder. Replace `parity_A1` with your recording name.

Required inputs include `labels`, `raw`.

```python
from pymicroglia.figure_tables.actions import draw
from practice_plots import prepare_plot

run = prepare_plot("tracking_tower")
draw(
    'tracking_tower', run,
    stem='parity_A1',
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="line"` when its inputs are present. Available views include `line`, `perimeter`.

Use this as a visual check. It does not establish a statistical finding.

| Parameter | Default | What it changes |
|---|---|---|
| `display_preset` | `'cd68'` | approved image display recipe (filter, pooled contrast, gamma, lookup table) for the reporter: cd68, cry1, rbm3 or none Choices include cd68, cry1, rbm3, none. |
| `tower_settings` | `{}` | overrides of the approved tracking-tower layout by TowerSettings field name (snapshot_interval_h, plane_gap_ratio, outline_width_pt, surface_opacity, ...); empty keeps the defaults |
