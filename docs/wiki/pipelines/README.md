# Pipelines

Pipelines compose ordinary keyed actions in a fixed scientific order and write
one manifest and review for the whole run.

| Pipeline | Entry point | Purpose |
|---|---|---|
| `auto_microglia` | Python pipeline | Auto-Organotypic registration and splitting, then U-Net masks, six Motion inputs, automatic frozen Motion tracking, configurable post-tracking eligibility, original-photon measurement, and outline review exports. |
| `dluc_single_cell` | Registered action and Python pipeline | Single-cell segmentation, traces, decoys, instrumental controls, rhythm tests, figures, and videos. |
| `photon_imaging` | Registered action and Python pipeline | Registration and photon-aware review products for multichannel bioluminescence recordings. |
| `bioluminescence` | Python pipeline | General registration, cosmic-ray cleaning, optional segmentation and rhythm analysis, then display. |
| `three_channel_imaging` | Python pipeline | Register multichannel data and branch to display-only movies. |

List the live pipeline modules, stages, and method versions:

```python
from pymicroglia import pipelines

for row in pipelines.describe():
    print(row)
```

Run a pipeline module directly:

```python
from pymicroglia.pipelines import get

pipeline = get("three_channel_imaging")
manifest = pipeline.run(
    r"C:\path\to\three-channel.ome.tif",
    claim="register the organotypic recording and inspect channel dynamics",
)
```

## Shared Guarantees

- Cosmic-ray removal never precedes registration.
- Display smoothing never feeds measurement.
- The run manifest records the stages actually executed.
- Existing run folders use an explicit `if_exists` policy.
- Exact upstream artefacts are reused when `reuse=True`.
- Review blockers are written for scientific decisions a process exit cannot settle.

## Drawing pages and fitting in parallel

Pipelines draw their figure pages in up to eight helper programs, using at most
half the processors and half the free memory. The files are the same as when they are drawn one by one.
Long batches of rhythm fits are shared in the same way, in pipelines, `states`,
`measure` and the figures that fit rhythms. Every fit returns the same numbers.
Batches of less than about four seconds stay in the main program.

| Setting | Behavior |
|---|---|
| not set (default) | Up to eight helpers, fewer when memory is short. Expect 1.2 to 1.7 GB in total for pipelines, about 2 GB for `states` and up to 6 GB for `period_method_audit`. |
| `PYMICROGLIA_PAGE_WORKERS=4` | Use four helpers. |
| `PYMICROGLIA_PAGE_WORKERS=1` | Do everything in the main program, which needs about 0.3 GB for pipelines and 1.4 GB for `period_method_audit`. |

## Existing Folder Policy

| `if_exists` value | Behavior |
|---|---|
| `"version"` (default) | Keep the previous run and create a versioned folder. |
| `"overwrite"` | Replace the existing run folder. |
| `"error"` | Refuse when the target exists. |
| `"skip"` | Return the existing manifest without recomputing. |

## Example to inspect

![Cell analysis grid with synthetic data](../plots/images/cell_analysis_grid.webp){ loading=lazy }

**Cell analysis grid.** Use the cell grid to choose which measurements to investigate. [See the example and settings](../plots/cell-analysis-grid.md).

## See Also

- [auto_microglia](auto-microglia.md)
- [Analysis flow](../concepts/analysis-flow.md)
- [Artefact store](../concepts/artefact-store.md)
- [Check a run](../getting-started/check-a-run.md)

## Saved tracked-cell workflows

- [Rhythm discovery](rhythm_discovery.md)
- [Method audit](method_audit.md)
- [Measurement relationships](measurement_relationships.md)
- [Cell behaviour states](behaviour_states.md)
- [Spatial coordination](spatial_coordination.md)
- [Intervention response](intervention_response.md)
