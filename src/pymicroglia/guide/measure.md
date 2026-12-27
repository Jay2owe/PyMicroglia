# Measure accepted identities

`pymicroglia.measure.measure(movies, output_dir=..., claim=...)` runs declared
modules over accepted identities. `enabled_modules` chooses modules;
`module_options` supplies validated settings by module name.
`frame_interval_min` and `microns_per_pixel` supply calibration where needed.

The registry declares required inputs, tables, columns and units.
`pymicroglia.measure.parameter_choices()` lists module choices.
Disabled optional evidence remains unavailable.

Movie tables retain identity and frame keys. Pooling retains recording origin.
Windows summarize declared observations. Contrasts aggregate to the declared
replication unit before calling Circadian Workbench. Input hashes and applied
module settings travel with the run.

## Light measures

Choose how a cell's light is measured by name wherever a measurement is asked
for (`metrics`, `reporter_metric`, a module's `metrics`), and with
`light_measure` in the image and video cell grids:

| Name | What it is | Saved column |
|---|---|---|
| `total` (default) | All light inside the outline grown by 3 px, field glow beside the cell taken off | `corrected_expanded_integrated_density_mean3` |
| `total_as_drawn` | The same, inside the outline exactly as drawn | `corrected_integrated_density_mean3` |
| `total_size_removed` | `total_as_drawn`, then the part that follows outline size taken off | `size_removed_integrated_density_mean3` |
| `total_with_background` | All light inside the outline as drawn, field glow left in | `integrated_density_mean3` |
| `per_pixel` | `total_as_drawn` divided by outline size | `corrected_mean_mean3` |

Each is a centred three-frame mean; the same column without `_mean3` holds
single frames. Two of them mix size with light. When outline size changes over
the day, `total_with_background` gains a daily change of glow and `per_pixel` a
daily change from the division, even if the cell's light is steady. That change
is a real rhythm in the cell's shape, not in its light. `total_size_removed`
does the opposite: a light rhythm that travels with a size rhythm is taken off
too. To see both, ask for `metrics=['total', 'area_px']`.

The grown outline never takes a pixel that is nearer another cell. Change the
3 px, or the background ring, with
`module_options={'expanded_intensity': {'margin_px': 2.0}}`.

`total_with_background` was the default until 0.7.0. Runs measured before this
change hold no grown outline, so their figures use `total_as_drawn` instead and
are labelled that way. Measure again to get `total`. A comparison of old and new
recordings uses `total_as_drawn` for all of them.
