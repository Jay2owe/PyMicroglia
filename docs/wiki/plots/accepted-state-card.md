# Observed accepted-state card

complete saved state profiles, exact real members, original-time traces and verified source image availability.

![Synthetic example of observed accepted-state card](images/accepted_state_card.webp)

[Open the full image](images/accepted_state_card.webp) / [All plot types](README.md)

## Draw this plot in Python

Set up the [practice data](practice.md) once. For your own data, omit the practice import and set `run` to your completed pipeline folder. Choose a matching page from the printed list. Page identifiers depend on your run.

Required inputs include `card_state_definitions.json`, `card_state_profiles.json`, `card_representatives.json`, `card_assignments.json`, `card_bouts.json`, `card_exposures.json`, `card_occupancy.json`, `card_cell_statistics.json`, `card_steps.json`, `card_source_traces.json`.

```python
from pymicroglia.figure_tables.actions import draw
from pymicroglia.visualisation.figures import figure_plans
from practice_plots import prepare_plot

run = prepare_plot("accepted_state_card")
items = [name for name, plan in figure_plans(run).items()
         if plan["figure"].replace("-", "_") == "accepted_state_card"]
print(items)
item = items[0]  # select the first matching report page
draw(
    'accepted_state_card', run,
    item=item,
    output_dir="figures", output_formats=("png",), dpi=105,
)
```

## Adjust and export

Set `dpi=300` for a higher resolution image. Set `output_formats=("svg",)` for editable vector output. Use a new output folder to keep both versions.

Choose a single panel with `view="profiles"` when its inputs are present. Available views include `profiles`, `population`, `traces`, `images`.

| Parameter | Default | What it changes |
|---|---|---|
| `state_card_features` | `None` | comma-separated saved feature names to show on accepted-state cards |
| `state_card_features_per_page` | `4` | maximum original-unit feature profiles per state card page |
| `state_card_low_membership` | `False` | include an explicitly labelled low-membership assigned example (true/false) |
| `state_card_images` | `True` | include exact-observation source imagery on state cards when available (true/false) |
| `state_display_order` | `None` | comma-separated order containing every accepted saved state ID |
| `state_display_names` | `{}` | JSON object mapping accepted state IDs to display labels |
| `evidence_page` | `1` | one-based page of saved selected-cell evidence |
| `image_filter` | `'none'` | display-only image denoising: auto-organotypic or none |
| `display_black_percentile` | `1.0` | percentile of the mean image mapped to the display floor |
| `display_white_percentile` | `99.0` | percentile of the image stack mapped to the display ceiling |
| `display_gamma` | `1.0` | display tone-curve exponent; below 1 lifts dim detail |
| `display_gain` | `1.0` | display-only multiplier for frame departures from their mean |
| `display_spatial_sigma` | `1.0` | display-only Gaussian smoothing width in pixels |
| `display_pool_px` | `4.0` | spatial pooling width for adaptive display denoising, in pixels |
| `display_sharpness` | `3.0` | sharpness of the adaptive display denoising transition |
| `display_noise_multiple` | `1.0` | noise-floor multiplier used by adaptive display denoising |
| `display_pad_frames` | `64` | mirrored frames at each end of adaptive display denoising |
