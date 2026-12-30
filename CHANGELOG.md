# Changelog

## 0.10.0 - 2026-12-30

The same data and settings now give the same p-values, whichever folder the data are in.
Heavy actions also use less memory.

- **Fixed: some results changed when data moved to another folder or were measured
  again.** These analyses shuffle samples, or pick frames and traces, with a fixed seed.
  They did so in an order that came partly from the run's identity. They now use the
  names of samples, recordings and cells. Expect small changes from earlier versions in:
  - `intervention_response`: p-values and intervals of paired responses and of
    independent control comparisons.
  - `behaviour_states`: the frames a state model learns from and the frame that stands
    for each held-out group, so the states themselves can differ. Also p-values and
    intervals of group comparisons.
  - `spatial_coordination`: p-values and intervals of sample comparisons.
  - `method_audit`: the representative traces chosen and the noise in made-up traces.
  Tests that try every possible arrangement of the samples give the same p-value as before.
- Less memory, with the same results. On a made-up recording of 60 cells and 480 frames,
  `cell_review` used 216 MB instead of 1,491, `measure` 689 MB instead of 2,105 and
  `tracking_tower` 2.0 GB instead of 9.2. Most other actions changed less: the middle
  saving at that size was 1.2 times.

## 0.9.1 - 2026-12-28

Recordings that already finished with their final corrections give the same results.

- Fixed: recordings with sparse tracks lost their final tracking corrections, when
  no object carried two motion tracks or no two cell names shared one. Track again
  any recording whose result says "final corrections failed".
- Fixed: a recording left with no eligible cell stopped the others in its run. It is
  now recorded as having no tracked cells.
- When Windows' 259-character path limit stops a tracking stage, the reason says so.

## 0.9.0 - 2026-12-28

Faster, with the same results. On a made-up recording of 60 cells and 480 frames,
`measure` took 22 s instead of 1,562 s and `measure_expanded_outlines` 7 s instead
of 760 s. Most other actions changed less: the middle gain at that size was 1.2 times.

- Also faster: cell card, follow and tracked-cell videos, image and video grids,
  recording barcodes, the tracking tower, cell review, object traces and decoy
  controls, the simulated rhythm test, and opening a cell in the workbench.
- The four videos of `three_channel_imaging_video` are made together, as far as
  free memory allows.
- Pipeline pages, and long batches of rhythm fits, are shared between up to eight
  helper programs. This uses more memory: 2.9 GB instead of 0.9 GB in
  `metric_rhythm_matrix`. Fewer start when memory is short, and
  `PYMICROGLIA_PAGE_WORKERS=1` turns them off.
- Cell pixels shared between measurement modules are now read-only, so one module
  cannot change another's input.
- Calculation threads follow the caller's rules for mixing number types. NumPy 2.1.0
  and 2.1.1 otherwise use older rules in a new thread.
- Fixed: `cells_on_screen` failed when a cell disappeared and came back, and
  `spatial_rhythm_maps` failed when a cell's outlines were long.

## 0.8.1 - 2026-12-28

One label changes. No period, p-value, rhythm call or light value does.

- **Rhythm labels in wide period searches.** `best_period_class` calls a period
  circadian-like when it is 18-30 h, Circadian Workbench's standard range,
  however wide the search is. Shorter periods are ultradian and longer ones
  infradian. In 0.7.0 and 0.8.0 the whole search range counted, so a 2-48 h
  search called an 8 h rhythm circadian-like. The default 18-30 h search gives
  the same labels as before. `circadian_band_hours` still sets another band. The
  cycle repeatability figure follows the same rule.
- The rhythm guide gives the current defaults: an 18-30 h search at alpha 0.01. It
  still gave the ones from before 0.7.0.
- `rhythm_methods.csv` declares its `reason` column, which says why a method gave
  no period.
- `pymicroglia.pipelines.native_red_green.measure_native` runs the red/green
  light step alone: tracked outlines moved onto the original camera frames, then
  both channels totalled there.
- `tools/recover_measurement_receipt.py` says what is missing when the
  run-receipt helper is not installed.
- The test suite passes from a fresh copy of the repository. It no longer needs
  files from the author's computer, and the recorded rhythm tables match the
  supported Circadian Workbench releases.

## 0.8.0 - 2026-12-27

The default light measure is now total light **in the outline grown by 3 px, with
the background removed** (`corrected_expanded_integrated_density_mean3`, was
`integrated_density_mean3`), in every
measurement, figure and cell grid. Periods and rhythm calls on light can change
when an analysis is run again. The background-left-in total mixes in outline
size, because a bigger outline collects more field glow.
`metrics=['total_with_background']`, or `light_measure='total_with_background'`
in the image and video grids, gives the earlier result.

- Five light measures by name: `total` (default), `total_as_drawn`, `total_size_removed`,
  `total_with_background` and `per_pixel`, each saved per frame and as a
  three-frame mean. Runs saved before this gain all but `total` when a figure
  opens them, and use `total_as_drawn` in its place, labelled as such.
- `best_stretch='5 days'` (or any length) in the trace grid analyses only each
  cell's most rhythmic stretch. Off by default. `{'days': 5, 'test': 'red_noise'}`
  gives a p-value that allows for the picking.
- `timepoints='2 h'` in the trace grid reads each cell every 2 h (any spacing), as
  an average or a single reading. Off by default.
- `cell_roi='My region.roi'` keeps only the cells inside any region you draw, or
  outside it. Off by default.
- New figure `whole_slice_trace`: the light of a recording's cells added together,
  once with every cell scaled to count equally and once as measured. Neither is
  divided by the number of cells.
- The trace grid keeps its own margins when a title is added, so the legend no longer
  covers cell names. One-measurement grids stop repeating its name per cell, and long
  period labels shrink instead of covering the cell's name.
- `expanded_intensity` now runs in every measurement that includes `intensity`.
- `significance_method='drift'` / `primary_rhythm_test='drift'`: Circadian
  Workbench's test for a rhythm beyond a slow reporter's own wandering, tested on
  all cells of a recording together. An option; no default test changes.
- The image and video grids take `light_measure`, and their report names it.
- Needs `circadian-workbench>=0.26.4,<0.27`. Workbench changes no result between 0.26.2
  and 0.26.4. FFT-NLLS period fits are about 28 times faster, or 200 times with
  `circadian-workbench[fast]`.

## 0.7.0 - 2026-12-23

Every rhythm setting now comes from Circadian Workbench. Pass any Workbench
setting by name through `workbench_settings` (pipelines, controls and figures)
or `workbench_config` (measure modules). The bin follows the recording's frame
interval from its metadata. These defaults move, so fresh results change:

| Setting | Was | Now (Workbench default) |
|---|---|---|
| Period search band | 2-48 h | 18-30 h |
| Period methods | lomb, chi_square, f | lomb |
| Rhythm alpha (periodogram) | 0.05 | 0.01 |
| JTK periods | 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 48 h | 20, 24, 28 h |
| JTK correction | none | bh |
| Measure-module detrend (rhythms, coupling, recurrence) | asymmetric least squares | none |
| Circadian band (rhythms, cycle repeatability) | 20-28 h | the period search band |
| Folded-day bin (rhythms) | 1 h | Workbench's bin (the frame interval) |
| Instrumental control Lomb band | 16-32 h (`run_controls`), 15-40 h with 800 periods (dLuc pipeline) | Workbench's band and grid |
| Instrumental control rhythmic power | 0.5, set here | Auto-Organotypic's calibrated value |
| Cell-grid recipe fit | FFT-NLLS on an asymmetric least squares detrend | Workbench's period method, no detrend |
| Cell-grid recipe correction and cycles | none; 2 cycles | bh; 3 cycles |
| Cell-grid FFT component test | on | off |

The removed `ls_pmin`, `ls_pmax` and `ls_n` arguments are now Workbench
settings: `period_min_hours` and `period_max_hours`; the period grid is Workbench's.

To reproduce earlier results, install the previous version
(`pip install "pymicroglia==0.6.0"`). The old cell-grid recipe can still be
asked for: `{"fit_method": "fft_nlls", "detrend": "asymmetric_least_squares",
"multiple_testing": "none", "min_cycles": 2, "fft_component_test": true}`. The
component test now names what it needs (`fit_method` fft_nlls, one of the
compatible detrends, `multiple_testing` none) when a recipe asks for it without
them. Projects saved before this release keep the settings they stored.

Circadian Workbench 0.20.1 -> 0.26.1 also changes results by itself. The changes
that reach this package's calls, each with the Workbench setting that restores the
earlier result (pass it in `workbench_settings`):

- Lomb-Scargle periods remove a straight-line trend first, BioDare2's rule
  (`lomb_period_rule="workbench"`). This reaches every cell and region rhythm
  test, the instrumental control and the grouped rhythm tables.
- Chi-square periods follow zeitgebr: its fold, P degrees of freedom, a
  Sidak-corrected line and no period when no peak crosses it
  (`chi_square_period_rule="workbench"`).
- F periodogram: phase-grouped folding, empty bins not counted, and a
  Sidak-corrected line (no setting restores these fixes).
- Classic JTK follows MetaCycle (`jtk_rule="workbench"`); eJTK searches every
  rise-and-fall split (`ejtk_asymmetries="symmetric"`).
- Rayleigh p is exact below 10 phases (`circular_rule="pycircstat2"`), which
  reaches the phase summaries of small groups of cells.
- FFT-NLLS (0.26.1) changes on recordings that pause: a step over 1.5 times the
  usual one, so a single missing frame counts. This reaches the FFT-NLLS period
  method and the old cell-grid recipe (`nlls_biodare_gap_rule="biodare"`).
  Evenly spaced recordings are unchanged.
- BioDare end points for `biodare_baseline` and `biodare_amp_baseline` continue a
  straight line and a 12-hour forecast (no setting restores the earlier one).
- Drift removal is named on Workbench's own outputs (0.26.1): its result tables
  gain a `drift_removal` column and its Methods paragraph names the drift removal
  applied before period estimation; settings records gain `detrend_scope`. No
  number moves.
- Compiled FFT-NLLS step solve (0.26.2): the same results, faster; settings
  records gain `nlls_biodare_solver_engine`.

Workbench's changelog has the evidence for each.

Dependencies: `circadian-workbench>=0.26.2,<0.27` and `Auto-Organotypic>=0.12.0,<0.13` (every
extra that names it).

The full test suite already had 68 failing tests before the port began; they
are listed in [docs/workbench-port-test-baseline.md](docs/workbench-port-test-baseline.md)
so they are not read as port regressions.

## 0.6.0

Use the standard install for the app and figures, or install the all extra for larger engines. The four-channel photon workflow is now photon_imaging. The three-channel registration and video workflow is three_channel_imaging. Update imports, action names and scripts to use these names. See the illustrated plot guide for all 92 figure types.

## 0.5.2

Open saved workflows from long Windows paths. The rhythm action now lists
the FFT-NLLS preset and requires Auto-Organotypic 0.11.3 or later in 0.11.

## 0.5.1

Fit a cell trace with optional background subtraction and export its period.

## 0.8.0 - 2026-12-27

## 0.5.0 - 2026-12-10

- Launch the branded PyMicroglia browser and desktop workbench. The
  Branching Cell mark also appears in the trace and correction reviewers.
- Use the Auto-Organotypic 0.11 series for the integrated workbench.
- Use Circadian Workbench 0.20 for period and phase estimates, input filters,
  optical rhythms and fitted-component displays. The cell-grid recipe uses
  Workbench's native FFT-NLLS defaults. When replaying an older recipe, remove
  the retired `nlls_max_components` and `nlls_improvement_alpha` overrides to
  use automatic component selection. Record the Workbench version with results.
- Include the JSON encoder required to save and reopen correction histories.
- The 0.4.0 release shipped the accepted Motion correction sequence and
  Circadian Workbench 0.15 support on its tracking branch. This release
  includes that correction sequence and rhythm adapter alongside the new
  workbench and the changes below.

- Add the **LV200 red outline refiner** (`refine_motion(method="lv200_red")`):
  the reviewed_v4 U-Net trained on Jamie's corrected LV200 CD68-mCherry
  outlines, run on each frame after its slow background glow is removed, with a
  cell cut of 0.70. Weights come from `PYMICROGLIA_LV200_WEIGHTS` or the source
  checkout's `development/cd68_lv200_mask_unet` run.
- Add `tracking.outline_morph`: a cell-frame where the refiner fell back to the
  tracking outline, or where the outline shrank below half or swelled past twice
  its neighbours' median area (3 frames either side), is replaced by a
  signed-distance morph of the cell's nearest good outlines (at most 5 frames
  away). Identities never change. `refine_motion` runs it by default for
  `lv200_red` and returns `measurement_labels`; the workbench refine job measures
  those labels.

- Add **Analyse recordings**, the workbench's new first page: drop a TIFF stack
  or a folder anywhere on the window (or paste a path), tick recordings, give
  each a name, condition, treatment, sample and notes, then **Run full
  analysis** to run `auto_microglia` (Auto-Organotypic's chain, cell masks,
  Motion tracking, measurement, grids, videos) with live stage progress and a
  Stop button. Bare stacks get a local-input manifest in
  `<folder>/pymicroglia_analysis/`; a folder with a microscope manifest runs as
  it is. Finished recordings open straight into the linked views.
- Recording labels are saved in the folder's `recording_labels.json`
  (Auto-Organotypic's shared store). `auto_microglia` writes condition and
  sample into every measured table's `condition` and `subject` columns, and
  group comparisons pick up labels edited after a run.
- The workbench still starts when the linked-views figure list fails to load,
  and request errors now show the server's message.
- "No recording reached the cell mask" now names the stage failures instead of
  blaming `cell_masks=False`.
- Saved Workbench run records (`workbench_run_record_json`,
  `significance_run_record_json`) store `cwd` as `.` when they name no input
  files, so tables and figures carry no machine folder and drawing no longer
  fails for analyses run outside the home folder.

- Make Motion tracking finish on every recording whose first identity stage
  finished. A stage from event resolution to accepted history that raises on a
  recording's data (for example a duplicate-identity check) is skipped and its
  input labels pass on unchanged; a failing final-correction stage publishes the
  accepted-history labels. Memory, file-lock and disk errors are retried twice
  in bounded, resumable mode before the deepest finished labels are published.
  Published fallbacks are marked `degraded` in the final `run.json`; every skip
  is listed in `pipeline_fallback_audit.json`, and a failed recording no longer
  stops the others (`failed_recordings`, `degraded_recordings`). Changed code or
  settings now recompute affected checkpoints instead of refusing to resume.
  Outputs are unchanged when no stage raises. The engine now also installs the
  reciprocal-pair and owner-identity accounting repairs that CD68 applied
  separately, and every accepted-history repair recomputes history made under a
  different repair version instead of refusing to resume. Two somas claiming
  one anchor name with no nearby bookend name now get separate names in the
  final-correction stage too, which replays tracking (MCG_10 and MCG_11 failed
  there). Deployment:
  `validation/completed_base_20261012/memory/never_fail_speed175/README.md`.
- Tests: the rhythm-derived spatial and tissue map checks, the measured-run
  comparison and the saved rhythm figures (`cd68_reporter_rhythm`,
  `metric_rhythm_matrix`, `all_cell_trace_grid`, `radial_occupancy_rhythms`)
  pin Motion's settings and reporter and compare Workbench outputs with a
  baseline re-recorded on Circadian Workbench 0.15.0
  (`tests/fixtures/motion_parity/workbench/`); all other columns still match
  Motion, and the `integrated_density_mean3` measurement added since is left
  out. The trace-grid checks expect the `asymmetric_least_squares` default
  detrend, and the JTK facade check keeps 85 points so its 2 h steps can name
  a 24 h period. The module and table counts include `expanded_intensity`.
  `tests/__init__.py` stops an installed third-party `tests` package from
  hiding the suite's helpers.
- Add a channel underlay to `tissue_tectonics` and `spatial_rhythm_maps`: name
  recorded inputs (`underlay=raw`) or images in label coordinates
  (`brightfield=bf_mean.tif`) and the maps are drawn over them, each channel
  painted through its house map and combined at `underlay_weights`, with
  `underlay_alpha` setting the pixel maps' opacity. Off by default; existing
  figures are unchanged. Each run records the channels in
  `underlay_channels.csv`.
- Add the trace reviewer (`/review`, `python -m pymicroglia.ui.trace_review open`):
  one grid of every cell's saved trace and rhythm fit across recordings, with
  sorting, batch include/exclude/star, a crop video synced to the trace, variant
  and metric overlays (same time window only), agent suggestions and a handoff
  bound to measurement hashes. Rhythm analyses accept a `label` and a
  recording-hour window. Older trace-grid figure folders can be imported once.
  Agents drive it through five registered `trace_review_*` actions.
  Guide: `src/pymicroglia/ui/README.md`.
- Add the `tracking_tower` figure: snapshot planes stacked along time with every
  saved identity linked by measured positions (line) or perimeter surfaces.
  The approved poster layout is the default (`TowerSettings`) and every value is
  configurable. Parity: `validation/tracking_tower_20261023/README.md`.
- Reduce complete-correction audit memory with reusable snapshots, streaming
  hashes and frame-wise provenance, and release consumed evidence before later
  tracking passes. Scientific correction archives and precision are unchanged.
  Measurement scope: `validation/completed_base_20261012/memory/README.md`.
- Update the packaged native Motion engine to the accepted October 12 speed
  implementation and recording-setting audit. Both execution modes install the
  same accepted optimization contexts and record correction-stage timings.
- New Motion inputs retain all source frames by default, supply their own
  acquisition interval, and no longer require five detected cells. Result
  alignment follows the configured frame exclusion, including exclusions over two.
- Integrate the complete round-218 attempt-4 correction sequence after native
  tracking, including generation of its gap-tracking and restoration evidence
  from each new recording. Final results use the completed correction output;
  native labels remain an immutable parent. Validation status and scope are in
  `docs/motion-complete-accepted-base.md`.

## 0.3.0 - 2026-09-23

- Add a post-Motion eligibility stage to `auto_microglia`. It defaults to
  excluding identities with internal gaps over four hours or at least 50%
  missing data from analysis only, while independent configurable views let
  users apply the same exclusions to review videos and still images. Motion
  labels and identity numbers remain unchanged.
- Add configurable tracked-cell video and still actions over original photons,
  using the accepted per-identity outside outlines. Width, opacity, colours,
  contrast, display-only smoothing, timestamps and playback are selectable.
- Require Auto-Organotypic 0.7.2 for frame-specific outline rendering.
- Keep the `rhythm` extra installable alongside the required Circadian
  Workbench 0.9 series.
- Package tracked-cell measurements, state analysis, clustering, cell-following
  videos and 84 figure actions inside PyMicroglia. The automated chain runs a
  frozen Motion tracker through its declared target; Motion retains its active
  tracking and review workflow.
- Add six result-dependent workflows with explicit claims, saved replay and
  scientific/display cache separation: rhythms, method audits, measurement
  relationships, accepted states, spatial coordination and interventions.
- Route all shared statistics through Circadian Workbench 0.9; preserve the
  configured estimator, significance test, sufficiency rules and provenance.
  Unknown rhythms have no default daily folding or common-period assumption.
- Give saved figures named views and move their data preparation outside the
  drawing layer. Save tables and figures through one artefact ledger per folder;
  keep metadata documents in the shared workings directory.
- Keep the original recording-manifest byte identity when adding figure plans,
  so saved replay and seeded scientific calculations retain their original inputs.
- Use explicit public parameter names where Motion meanings differed from existing
  actions: `state_method`, `cell_count`, `ring_count` and
  `transition_normalisation`. Historical Motion plot/film arguments are translated
  by the compatibility command; measurement choices and numerical operations remain unchanged.
- Include searchable package guidance, generated action descriptions and context
  files. Add the `states` optional dependencies and preserve legacy table names
  when reading typed saved pipeline results.


- Depend on `Auto-Organotypic>=0.7,<0.8`, and take that release's conventions
  registry as the one place a run's colours live. `auto_microglia` writes
  the chain's resolved `conventions.json` beside its own record and draws its
  cell traces under it; `three_channel_imaging` declares the green and red its name
  promises to the registry, writes it in the run folder and draws its four
  movies from it; `photon_imaging` keeps its hand-composed purple and
  records that it is explicit. The trace panel's first colour is the
  registry's inside a run and the house dLuc outside one, as before.
  `trace_tables.detrend` calls `auto_organotypic.baselines` by name and keeps
  only the panel's own shading margin; `normalise` stays, with the reason
  written down. Nothing this package draws changes outside a run of the
  chain, and its frozen panel fixtures hold.

- Put the learned mask **inside** Auto-Organotypic's chain rather than in a loop
  after it. That package now publishes `register_stage`, and
  `auto_microglia.register()` — called on import — adds `cell_masks` after
  `split`, owned by PyMicroglia. It is a stage there in every sense: addressable
  as `stages=("cell_masks",)` and `since="cell_masks"`, dropped by `skip=`,
  configured with `cell_masks_options` checked against `cell_masks.mask_run`'s
  live signature before any stage runs, reported in the chain's own record with
  this package named as its owner, announced through `on_progress`, and given
  its own row in the `what_would_run` staleness grid — the one step in this
  pipeline that costs minutes, so the one worth being able to ask about before
  paying for it. One run, one record: the run used to be split across the
  chain's record and a manifest written here, which nobody who was not present
  could read as a single run.
- Keep a plain Auto-Organotypic run unchanged on a machine with PyMicroglia
  installed: the stage registers as `opt_in=True`, and naming its options is how
  it is asked for — that package's own rule for its exports and its review. So
  `cell_masks=False` now adds *nothing* to the call rather than adding a skip,
  and what reaches the chain is its own default run.
- Read the still mask's labels back from the file the record names instead of
  passing an array between two functions in one process. A run record names a
  file and never contains one, and a label image per recording inside a JSON is
  how a run record becomes the largest thing in the output tree.

- Add the `auto_microglia` pipeline: Auto-Organotypic's whole chain — instrument
  pull, broad crop, RIPR registration, trim, split — with microglia defaults, and
  then the learned cell mask, cell traces and the handoff to Motion. It calls
  `auto_organotypic.pipeline.run_pipeline` and passes every keyword through
  rather than restating its parameter block, so a stage, parameter or default
  that package gains arrives here with no edit. `auto_microglia.differences()` is
  the complete list of what it decides differently and the tests assert it is
  complete.
- Default `outline`, `trace` and `spatial` off in that pipeline: these recordings
  often contain no SCN, and an outline of something that is not there would
  orient and crop every stage below it around a mistake. Off is a default, not a
  removal — `outline=True` restores the SCN half whole at Auto-Organotypic's own
  settings, `region_traces` and `spatial` follow it unless given, and asking for
  either without it is refused at the keyword rather than several stages later on
  a missing file. Skipping it loses no trace — `region_trace.run` takes
  `labels=`, so the maintained trace, control and rhythm engine runs on cell
  labels instead of outline lobes.
- Enforce the inverse stage order there: in `auto_microglia` the learned mask is
  what finds the cells, so a measurement logged before it is refused, where in
  `dluc_single_cell` the mask is a branch off a finished measurement and the
  opposite is refused. The accepted seedless detector is not used in the new
  pipeline — it needs a 14 hour window and keeps only cells that hold still —
  and is untouched where it can be used.
- Write a recipe beside every learned mask and reuse the mask when it matches,
  so re-running a folder does not pay for the network pass again — minutes per
  recording, against seconds for everything else in the run. Keyed on the
  *pictures* rather than on the recording: a stack prepared with a different
  window, or without the cosmic-ray step, is a different set of pictures from the
  same file, and a key naming only the file would hand back a mask of something
  else. `force=True` (the chain's own word) or `reuse=False` masks again.
- Report progress from the mask step in the shape Auto-Organotypic's own stages
  use, so a watcher told about every other stage is told about the slowest one
  too instead of seeing a run that appears to have stopped.
- Leave `mask_window_h` out rather than forward it as `None`: the window's
  default is the duration the weights were trained on and lives next to them, so
  passing `None` asked that function to treat "not specified" as a number.
- Refuse an `auto_microglia` run whose `NOT_OURS` names a stage the installed
  Auto-Organotypic no longer has. `skip` is filtered against the stage list and
  an unknown name in it is ignored, so a rename upstream would have left every
  recording outlined, oriented and cropped around a two-lobe structure these
  recordings do not contain — a full run of confident, wrong results, with no
  error. `AO_STAGES` and `CLAIMED` are the other two copied lists and each has a
  test comparing it against the live package; nothing else in the module names
  anything of that package's, so everything else follows it with no edit.
- Rename the chain's `review` stage to `chain_review` inside `auto_microglia`,
  the one keyword of Auto-Organotypic's that cannot pass through under its own
  name: `review` is a `pymicroglia.review.Review` in every pipeline of this
  package, so `review=True` bound to that and raised `'bool' object has no
  attribute 'as_records'` instead of asking for the scorecard.
  `auto_microglia.CLAIMED` is the whole translation layer and a test asserts it
  stays whole, so the next colliding name fails a test rather than a run.
- Add `cell_masks.mask_still`: one label image from the mean of every frame, so a
  cell is one region for the whole recording, which is what a trace needs and
  what a per-frame mask cannot give.
- Add `pipelines.motion_handoff`: writes `motion/motion_inputs.json` in the
  Motion project's own `config.json` vocabulary, pinning each registered stack
  where it already is, plus its masks, by path and SHA-256. The stacks Motion
  computes itself are listed under `still_missing` rather than written empty.
  Motion is not installed, so the stage reports `pending` with the sentence that
  would make it ready instead of raising mid-run.
- Add `pymicroglia.learned_mask`: a mask for a single exposure, for the
  recordings the accepted seedless detector cannot serve because it needs a
  14 hour window. Normalise, a small U-net, then grow each seed out into its
  processes. Weights are not shipped; `PYMICROGLIA_MASK_WEIGHTS` names the run,
  so a mask always traces back to the round that produced it.
- Warn rather than refuse when a recording's pixel size is not one the weights
  were trained on. The failure is otherwise silent: a 2x mismatch costs a third
  to a half of the cells and the mask still looks reasonable.
- Add the `mask` extra (torch, scikit-image), imported inside the functions that
  need it so a machine without them still imports `pymicroglia`.
- Add `learned_mask=True` to the `dluc_single_cell` pipeline: the same mask as
  an opt-in branch off a finished run, written as probability, labels and mask,
  one stack each. It runs after the measurement and changes no number the run
  reports; `check_stage_order` refuses a run shaped the other way round. Two
  runs that differ only in whether they asked for it share a run folder, since
  they are the same analysis.
- Add `controls.read_findings`, and make the instrumental control work again.
  Auto-Organotypic stopped returning `instrumental_rhythm_detected`, `passes` and
  `dluc_clean` on 2026-09-14 because a per-recording pass mark cannot tell a
  filled well's own glow from the incubator. `run_controls` was still
  subscripting two of those keys and raised `KeyError` on every real call, and
  `dluc_single_cell` read the other two through `.get` with defaults, so every
  run reported no instrumental cycle and a clean bioluminescence channel
  whatever the control had seen. The judgement is now made once, from the
  readings, at the threshold the control was run at.
- Add `development/`, where an analysis is proved before any of it becomes a
  module, with the single-frame mask rounds as its first occupant.

## 0.2.0 - 2026-08-26

- Move longitudinal image reading, registration, cosmic-ray correction,
  filtering, rhythm analysis and the keyed artefact store to Auto-Organotypic while
  retaining PyMicroglia's public adapters.
- Save SVG, PDF, PNG, JPEG, TIFF, WebP, AVIF and HEIF figure variants through
  ReproFig with exact plotted tables, source provenance and configurable
  resolution.
- Add opt-in proof policies, controlled promotion and canonical publication
  workbooks while preserving the ordinary one-call figure workflow.
