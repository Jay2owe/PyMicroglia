# Spatial coordination

Test declared spatial questions against fixed-location random-label nulls. Reports distinguish coverage, simultaneous effects, temporal ordering, proximity and compatible timing.

The public action is `spatial_coordination`; its request declares `pipeline: "spatial-coordination"`.
Pass a validated request object or JSON path as `pipeline_request`, with the saved
measurement `run` and a human-written `claim`. Multiple recordings require
pooled tables. `only` selects steps with their prerequisites.

Inspect `pymicroglia describe spatial_coordination` for current arguments. Request fields
are validated by the workflow before execution. Scientific and presentation
settings are separate. Reuse requires matching code and unmodified evidence.

Open the generated `index.html` for linked outcomes, figures, and exclusions.
Changing presentation reads the exact saved results; it does not silently rerun
scientific calculations. Keep the shared ledgers with copied evidence.

## Example to inspect

![Supported spatial connections with synthetic data](../plots/images/spatial_coordination_connections.webp){ loading=lazy }

**Supported spatial connections.** Check which cells are connected and how close they are. A connection alone cannot establish causation. [See the example and settings](../plots/spatial-coordination-connections.md).
