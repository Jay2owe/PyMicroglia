# Look up an action

Find an operation in the table or [browse examples by appearance](../plots/README.md). Each name is the exact action identifier. To inspect settings in Python, substitute the action you need.

```python
import pymicroglia as mg
print(mg.describe("register"))
```

[Inspect an action in the terminal](using-actions.md) or [run a complete pipeline](../pipelines/README.md).

## All actions

| Action | What it does |
|---|---|
| [`accepted_state_card`](../plots/accepted-state-card.md) | Observed accepted-state card |
| [`active_span`](../plots/active-span.md) | Daily active windows with comparable supported periods |
| [`all_cell_trace_grid`](../plots/all-cell-trace-grid.md) | All measured cell traces |
| [`audit_decisions`](../plots/audit-decisions.md) | Saved method audit decisions |
| [`audit_disagreement`](../plots/audit-disagreement.md) | Saved method audit disagreement |
| [`audit_focused`](../plots/audit-focused.md) | Focused saved method evidence |
| [`audit_performance`](../plots/audit-performance.md) | Saved method audit performance |
| [`audit_periods`](../plots/audit-periods.md) | Saved method audit periods |
| `automatic_scn_outline` | Draw the accepted A007 two-lobe SCN outline from a registered red-channel time mean or selected hyperstack channel using a mean, maximum projection or chosen frame and valid-field mask, either retain that selected plane or stream one transform across every stack plane, apply the accepted A006 top-up orientation by default, and write a mask-relative square crop. |
| `background` | Estimate the off-tissue background from the structural channel, never from the image corners, and check the tissue mask actually contains the bioluminescence. |
| `behaviour_states` | Run the behaviour states workflow on saved measurement tables. |
| [`breakout_triggered_average`](../plots/breakout-triggered-average.md) | Responses around ranked measured frames |
| [`breath_trace`](../plots/breath-trace.md) | Cell-footprint area gained, lost and retained between frames |
| [`cd68_reporter_rhythm`](../plots/cd68-reporter-rhythm.md) | Reporter rhythms of individual cells |
| [`cell_analysis_grid`](../plots/cell-analysis-grid.md) | Cell analysis grid |
| `cell_card_video` | Animate sharp original cell crops alongside their raw intensity, three-frame mean and mask-area traces with a synchronized native-time cursor. |
| `cell_eligibility` | Audit final Motion identities and write independent analysis, video and image label views without changing tracking or renumbering cells. |
| [`cell_grid`](../plots/cell-grid.md) | Cell grid |
| [`cell_group_comparison`](../plots/cell-group-comparison.md) | Cell and group comparison |
| `cell_image_grid` | Show every selected tracked cell through its best cycle or one shared event window using the Auto-Organotypic image grid. |
| [`cell_lifecycle_events`](../plots/cell-lifecycle-events.md) | How cell tracks began, ended and divided |
| [`cell_lifecycle_summary`](../plots/cell-lifecycle-summary.md) | Track events across the recording |
| `cell_overlay` | Draw the segmented objects as outlines over the tissue and the bioluminescence they were found in, with each object's local background ring. |
| [`cell_report_card`](../plots/cell-report-card.md) | Cell image and measurement report card |
| `cell_review` | Export an offline linked shape-change map, rotatable outline history, animated cell cards and clickable recording barcode from saved identities and sharp original images. |
| [`cell_state_time_summaries`](../plots/cell-state-time-summaries.md) | Saved cell state time summaries |
| [`cell_state_timelines`](../plots/cell-state-timelines.md) | Cell states in original recording time |
| [`cell_time_sculpture`](../plots/cell-time-sculpture.md) | Observed cell outlines through time |
| [`cell_trace_card`](../plots/cell-trace-card.md) | Original cell image and its measured traces |
| `cell_video_grid` | Play every selected tracked cell through the original recording in a purple grid with live mask outlines and moving crops across mask gaps. |
| [`cells_on_screen`](../plots/cells-on-screen.md) | Cells on screen, persistence and lifespan |
| [`change_ledger`](../plots/change-ledger.md) | Per-cell changes between declared windows |
| `channel_figure` | Draw each channel's frame and intensity histogram side by side, so a swapped or bleeding channel is visible before anything is measured. |
| [`clock_face`](../plots/clock-face.md) | Detected cycle position and oscillation amplitude |
| `cluster` | Learn whole-cell fingerprints and describe cohort clusters with held-out reconstruction checks. |
| `composite_video` | Render timestamped red/green microglia composite videos from registered two-channel stacks, correcting autofluorescence drift with a display-only endpoint gain curve. |
| [`conservation_ledger`](../plots/conservation-ledger.md) | Gross footprint exchange against net size change |
| [`contact_ledger`](../plots/contact-ledger.md) | Contact-pair measurement similarity |
| [`contrast_forest`](../plots/contrast-forest.md) | Declared comparisons |
| `contrasts` | Test every declared contrast over an existing run's pooled tables, one row per contrast per metric, corrected within each declared family. Pending until the Circadian Workbench importer of the rhythm stage lands. |
| `cosmic_ray_preview` | Draw one frame before and after cosmic-ray removal beside the replacement mask, choosing the frame that lost the most pixels. |
| [`displacement_curves`](../plots/displacement-curves.md) | How centroid displacement grows with elapsed time |
| `display_filter` | Minimally filtered bioluminescence display that keeps the background visible so the channel merges without looking clipped; display only. |
| `dluc_single_cell` | Segment and trace single-cell dLuc bioluminescence from a registered time-lapse, with detrending, rhythmicity tests, instrumental controls, quality-control figures and publication videos. |
| `export_registered_stack` | Export cropped registered raw two-channel stacks with no unmixing, normalisation or rescaling. |
| `export_roi` | Write a RoiSet.zip Fiji can open: one region per segmented object, plus the SCN region and its two lobes. |
| `extract_traces` | One trace per segmented object, with its local ring subtracted, and dF/F against each trace's window mean rather than an instantaneous rolling baseline. |
| `follow` | Review accepted cell identities over the recording, lifespan or recorded event windows; display only. |
| `frames_figure` | Draw the first, middle and last frame of every channel with its timestamp, which catches a wrongly ordered hyperstack in three plane reads. |
| [`identity_trajectories`](../plots/identity-trajectories.md) | Centroid paths with independent measured encodings |
| [`independence_map`](../plots/independence-map.md) | Phase difference against distance between cells |
| [`intervention_cell_report`](../plots/intervention-cell-report.md) | Intervention cell report |
| `intervention_response` | Run the intervention response workflow on saved measurement tables. |
| [`intervention_response_overview`](../plots/intervention-response-overview.md) | Intervention response overview |
| [`intervention_response_patterns`](../plots/intervention-response-patterns.md) | Intervention response patterns |
| [`intervention_response_timing`](../plots/intervention-response-timing.md) | Intervention response timing |
| [`intervention_response_traces`](../plots/intervention-response-traces.md) | Intervention response traces |
| [`intervention_rhythm_changes`](../plots/intervention-rhythm-changes.md) | Intervention rhythm changes |
| [`intervention_sample_effects`](../plots/intervention-sample-effects.md) | Intervention sample effects |
| [`mask_change_map`](../plots/mask-change-map.md) | Changes in one saved cell mask |
| `measure` | Turn tracked labels into tables: one row per cell per frame, rolled up per cell and per frame, one folder per kind of table with one ledger each, and a manifest that fingerprints what went in and what came out. Every registered measurement module runs unless told which. |
| `measure_expanded_outlines` | Compare original, exclusively expanded and background-corrected cell totals; every supplied cell limits growth. |
| `measure_fixed_apertures` | Measure constant circle or square footprints following supplied native cell centroids; retain gaps and report overlap. |
| `measure_missing_gaps` | Optionally measure original photons in stable missing-cell gaps after tracking, using the nearest accepted outline; write separate proposal rows only. |
| [`measurement_lag_profiles`](../plots/measurement-lag-profiles.md) | Measurement lag profiles |
| [`measurement_relationship_overview`](../plots/measurement-relationship-overview.md) | Measurement relationship overview |
| [`measurement_relationship_populations`](../plots/measurement-relationship-populations.md) | Measurement relationship populations |
| [`measurement_relationship_reports`](../plots/measurement-relationship-reports.md) | Measurement relationship reports |
| `measurement_relationships` | Run the measurement relationships workflow on saved measurement tables. |
| `method_audit` | Run the method audit workflow on saved measurement tables. |
| [`metric_rhythm_matrix`](../plots/metric-rhythm-matrix.md) | Rhythms across selected measurements |
| [`negative_space`](../plots/negative-space.md) | Field coverage by occupancy source |
| [`neighbour_coordination`](../plots/neighbour-coordination.md) | Neighbour coordination across the tissue |
| [`null_channel_phase_test`](../plots/null-channel-phase-test.md) | Tracker uncertainty channels through the selected rhythm analysis |
| [`own_clock_composite`](../plots/own-clock-composite.md) | Recording-time and peak-aligned population traces |
| [`patch_ledger`](../plots/patch-ledger.md) | Per-cell territory coverage and pixel revisits |
| [`period_method_audit`](../plots/period-method-audit.md) | Period-method audit |
| [`phase_compass`](../plots/phase-compass.md) | Within-cell metric coupling across time lags |
| `photon_imaging` | Register four-channel bioluminescence time-lapses on the bright-field channel and render photon-aware bioluminescence videos and quality-control figures, leaving the saved TIFF as raw transformed counts. |
| [`pixel_fate_flow`](../plots/pixel-fate-flow.md) | Pixel fate across selected windows |
| `pool` | Concatenate an existing run's per-movie tables into <run>/pooled/, recording which movies contributed to each table, how many rows each gave and which columns one movie had that another did not. |
| [`predictability_clock`](../plots/predictability-clock.md) | Next-state mismatch over an explicitly declared cycle |
| `publication_workbook` | Combine ReproFig figure data and every declared statistical test into one verified journal Excel workbook. |
| [`radial_occupancy_rhythms`](../plots/radial-occupancy-rhythms.md) | Rhythms of relative radial occupancy |
| [`recording_barcode`](../plots/recording-barcode.md) | Saved cell measurements across native frames |
| [`recurrence_wall`](../plots/recurrence-wall.md) | Returns to previous measured states |
| `red_only_video` | Linearly unmix microglial mCherry from autofluorescence on every raw frame, apply the saved registration transform, and export registered two-channel stacks plus timestamped red-only videos. |
| [`regime_programmes`](../plots/regime-programmes.md) | Similarity of saved cell state sequences |
| [`regime_reporter_bridge`](../plots/regime-reporter-bridge.md) | Reporter signal inside and outside one shape regime |
| [`regime_ribbon`](../plots/regime-ribbon.md) | Size-and-movement subgroup assigned to every cell-frame |
| [`regime_transitions`](../plots/regime-transitions.md) | Observed behavioural regime transitions against shuffled time |
| `register` | Register a time-lapse by translation-only phase correlation on a stable channel, applied to every channel at full resolution. |
| `register_three_channel` | Register three-channel time-lapses on the red neuronal channel. |
| `registration_figure` | Draw the per-frame translation registration applied and the residual it left, from the stored shift table rather than from pixels. |
| `remove_cosmic_rays` | Replace cosmic-ray damage using one outlier rule asked of a pixel, of a line and of the bleed off a saturated pixel, after registration. |
| `remove_static_background` | Remove the static background and shot noise for display only, preserving pulse amplitude at circadian periods. |
| [`reporter_shape_timing`](../plots/reporter-shape-timing.md) | Reporter-to-shape timing across the tissue |
| [`rhythm_agreement`](../plots/rhythm-agreement.md) | Agreement between detected rhythms |
| [`rhythm_cell_report`](../plots/rhythm-cell-report.md) | Selected cell rhythm evidence |
| `rhythm_discovery` | Run the rhythm discovery workflow on saved measurement tables. |
| [`rhythm_group_comparison`](../plots/rhythm-group-comparison.md) | Rhythm-defined measurement groups |
| [`rhythm_pair_report`](../plots/rhythm-pair-report.md) | Saved compatible timing evidence |
| [`rhythm_screen`](../plots/rhythm-screen.md) | Complete cell rhythm screen |
| [`rhythm_screen_summary`](../plots/rhythm-screen-summary.md) | Detection and period support |
| [`rhythm_strength`](../plots/rhythm-strength.md) | Explicit daily-profile amplitude and stability |
| [`rhythm_time_matrix`](../plots/rhythm-time-matrix.md) | Saved measurements over time |
| [`rhythm_timing_matrices`](../plots/rhythm-timing-matrices.md) | Timing and separate consistency |
| [`rhythm_trace_grid`](../plots/rhythm-trace-grid.md) | Selected cells on recording time |
| [`rhythmicity_above_noise`](../plots/rhythmicity-above-noise.md) | Rhythm calls against a drift-matched noise floor |
| `roi_overlay` | Draw stored regions over the frame they were drawn on, so a region decision can be checked once instead of re-made every run. |
| `run_controls` | Area-matched decoys placed on tissue and read in absolute counts, plus the instrumental control that tests whether a rhythm is also off tissue, in another channel, or in image sharpness. |
| [`second_verse`](../plots/second-verse.md) | Within-cell repeatability of a detected cycle |
| `segment` | Detect still cells by soma prominence and watershed, then sweep for further candidates. No minimum cell area, by rule. |
| [`sholl_kymograph`](../plots/sholl-kymograph.md) | Radial occupancy from soma over time |
| `spatial_coordination` | Run the spatial coordination workflow on saved measurement tables. |
| [`spatial_coordination_connections`](../plots/spatial-coordination-connections.md) | Supported spatial connections |
| [`spatial_coordination_overview`](../plots/spatial-coordination-overview.md) | Spatial evidence overview |
| [`spatial_coordination_pair_card`](../plots/spatial-coordination-pair-card.md) | Selected cell-pair report |
| [`spatial_coordination_samples`](../plots/spatial-coordination-samples.md) | Spatial sample comparisons |
| [`spatial_rhythm_maps`](../plots/spatial-rhythm-maps.md) | Rhythm periods and peak timing across the tissue |
| [`spatial_rhythm_progression`](../plots/spatial-rhythm-progression.md) | Rhythm progression across space |
| [`stable_traits_versus_states`](../plots/stable-traits-versus-states.md) | Within-cell versus between-cell variability |
| `stack_to_mp4` | Render a TIFF time-lapse stack as an MP4 at a stated number of experimental hours per second, through a named colour map. |
| [`state_histories`](../plots/state-histories.md) | Shared states, different cell histories |
| [`state_profiles`](../plots/state-profiles.md) | Observed profiles of accepted states |
| [`state_sample_comparisons`](../plots/state-sample-comparisons.md) | Saved sample state comparisons |
| [`state_support_summary`](../plots/state-support-summary.md) | Support for a shared state vocabulary |
| `states` | Learn shared cell-frame states and describe their dynamics and separately tested rhythms. |
| [`step_size_distribution`](../plots/step-size-distribution.md) | Frame-to-frame step size distribution |
| [`surveillance_not_translocation`](../plots/surveillance-not-translocation.md) | Per-cell measurement density |
| [`territory_anchoring`](../plots/territory-anchoring.md) | Cell-centre spatial range relative to cell size |
| `test_rhythm` | Period and cosinor for every trace, from circadian-workbench, and refused outright for a source with no instrumental control. |
| `test_simulation_rhythm` | Optional simulation-based rhythm test through detected outlines, with shared recording optics, summed light and conditional block significance. |
| `three_channel_imaging_video` | Render timestamped green/red videos from a registered three-channel organotypic time-lapse and audit which channel is which, leaving the scientific data unnormalised. |
| [`tissue_coverage_gaps`](../plots/tissue-coverage-gaps.md) | Gaps in tissue coverage over time |
| [`tissue_expansion_sequence`](../plots/tissue-expansion-sequence.md) | Within-cell changes across the tissue |
| [`tissue_tectonics`](../plots/tissue-tectonics.md) | Cell coverage and motion across the tissue field |
| `trace_panel` | Draw a stack of time-trace panels from one or more trace CSVs, choosing which trace goes in which panel, merging several onto one panel, with independent control of colours, detrend, grey underlay, edge shading, time window, x ticks and vertical lines. |
| `trace_review_create` | Create or extend the trace review for a run's recordings, where Jamie includes, excludes and stars cells. |
| `trace_review_handoff` | Read Jamie's frozen trace review decisions for downstream analysis, flagging recordings re-measured since. |
| `trace_review_import` | Convert an older trace-grid figure folder (statistics.csv, figure_data.csv, sources.csv) into a trace review variant. |
| `trace_review_suggest` | Record agent include/exclude suggestions in a trace review; they are shown to Jamie and never applied as decisions. |
| `trace_review_variant` | Run one rhythm-analysis variant (method, detrend, metrics, label, time window) over every recording in a trace review. |
| `track` | Give every cell an identity that outlives a frame: link the masked regions of one recording through movement, merges, splits and temporary invisibility, and write the label stack, the unclaimed ledger, the provenance sidecar, the motion evidence and the decision tables the measure step reads. Runs the frozen Motion engine shipped with the wheel. |
| `tracked_cell_image` | Draw configurable per-identity outlines over one original-photon frame for a still quality-control image. |
| `tracked_cell_video` | Draw configurable per-identity outlines over the original photon movie using the accepted review-video display defaults. |
| [`tracking_tower`](../plots/tracking-tower.md) | Saved identities followed through stacked snapshot planes |
| `unmix` | Linearly unmix a signal channel from a scaled autofluorescence channel, per frame, with one constant coefficient for the whole recording. |
| [`upheaval_events`](../plots/upheaval-events.md) | Large cell-footprint changes through time |
| [`whole_slice_trace`](../plots/whole-slice-trace.md) | Whole-slice light, cells added together |
| `window` | Re-roll an existing run's summaries inside declared windows, per cell and per frame, with each window's values against its baseline window. Re-measures nothing. |

## Tracked-cell analysis

- [Tracking handoff](tracking.md)
- [Tracked-cell measurements](measure.md)
- [Unknown rhythms](rhythms.md)
- [Cell-frame states](states.md)
- [Whole-cell groups](clustering.md)
- [Lifecycle and films](lifecycle.md)
- [Figures and views](figures.md)
