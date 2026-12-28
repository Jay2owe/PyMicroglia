"""One gateway from cell traces into Circadian Workbench.

Circadian Workbench owns the scientific implementations.  This module only
translates the analysis package's ``hours, values`` arrays into the timestamped
frame its core accepts and translates the returned rows back into plain dicts.
Keeping that seam here means future circadian analyses can be added without
copying another implementation into ``analysis.modules``.

Only this module imports Circadian Workbench. Private adapters preserve the
recording clock, option inheritance, and result table contract.
"""

from __future__ import annotations

from copy import deepcopy
from contextlib import contextmanager
from contextvars import ContextVar
import json
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .baseline_defaults import FFT_COMPONENT_DETRENDS

import circadian_workbench as cw
_test_components = cw.component_significance.test_components

WORKBENCH_VERSION = cw.__version__


def run_record_json(record):
    """A completed run record as a table cell, without the folder it ran from.

    Replay resolves only recorded input files against ``cwd``; a record that
    names none keeps ``.``, so saved tables and the figures drawn from them
    carry no machine path.
    """
    def portable(item):
        item = dict(item)
        item["children"] = [portable(child) for child in item.get("children", [])]
        if not item.get("sources"):
            item["cwd"] = "."
        return item
    return json.dumps(portable(record), allow_nan=False)

# New uniform entrance: exactly Workbench's arguments, defaults, units, caller
# and completed-result/figure contract. No Motion preset or history lookup.
trace = cw.trace
describe = cw.describe


def test_simulation_recording(hours, values, responses, outline_areas, candidates, **options):
    """Recording-wide optical rhythm test through Workbench's public module."""
    engine=getattr(cw,'optical_rhythm',None)
    if engine is None:
        raise RuntimeError('Update Circadian Workbench to a build with optical_rhythm support')
    return engine.test_recording(hours,values,responses,outline_areas,candidates,**options)


def cell_analysis_catalogue():
    """Workbench UI and core plots that accept a single measured cell."""
    grid = getattr(cw, 'analysis_grid', None)
    return {} if grid is None else grid.catalogue()


def fft_component_values(hours, estimate):
    function = getattr(cw.display_values, 'fft_nlls_component_values', None)
    if function is None:
        raise RuntimeError('Update Circadian Workbench to enable native component displays')
    return function(hours, estimate)


def fft_component_test_significant(test, alpha):
    return cw.display_values.fft_component_test_significant(test, alpha)


def fft_component_test_label(test, period):
    return cw.display_values.fft_component_test_label(test, period)


def test_fft_component_view(definition, **settings):
    return _cell_grid_api().test_fft_component_view(definition, **settings)


def style_fft_component_view(definition, tests, **settings):
    return _cell_grid_api().style_fft_component_view(definition, tests, **settings)


def fft_component_lanes(definition):
    return _cell_grid_api().fft_component_lanes(definition)


def _cell_grid_api():
    grid = getattr(cw, 'analysis_grid', None)
    if grid is None:
        raise RuntimeError('Update Circadian Workbench to a build with analysis_grid support to use Cell analysis grid')
    return grid


def validate_cell_analysis(analysis, **options):
    return _cell_grid_api().validate(analysis, **options)


def analyze_cell_view(hours, values, **options):
    return _cell_grid_api().analyze(hours, values, **options)


def analyze_cell_views(hours, values, **options):
    return _shared_cell_grid_api().analyze_many(hours, values, **options)


def cell_grid_shape(count, rows=None, columns=None):
    return _shared_cell_grid_api().grid_shape(count, rows, columns)


def create_cell_grid(canvas, **options):
    return _shared_cell_grid_api().create_layout(canvas, **options)


def create_cell_grid_lanes(canvas, **options):
    function = getattr(_cell_grid_api(), 'create_lane_layout', None)
    if not callable(function):
        raise RuntimeError('Update Circadian Workbench to enable stacked cell-grid lanes')
    return function(canvas, **options)


def overlay_cell_views(panels, **options):
    function = getattr(_cell_grid_api(), 'overlay', None)
    if not callable(function):
        raise RuntimeError('Update Circadian Workbench to enable native cell-grid overlays')
    return function(panels, **options)


def _shared_cell_grid_api():
    grid = _cell_grid_api()
    if not all(callable(getattr(grid, key, None)) for key in ('analyze_many', 'grid_shape', 'create_layout')):
        raise RuntimeError('Update Circadian Workbench to a build with shared cell-grid support')
    return grid


def cell_view_data(definition):
    return _cell_grid_api().figure_data(definition)


def empty_cell_view(title, reason):
    return _cell_grid_api().empty(title, reason)


def draw_cell_views(panels, **options):
    return _cell_grid_api().draw(panels, **options)

def rhythm_environment() -> dict:
    """Public catalogue provenance, including same-version editable engine identity."""
    return deepcopy(cw.call("period_methods").run_record["environment"])


_ANALYSIS_CAPTURE = ContextVar("pymicroglia_analysis_capture", default=None)


def verify_rhythm_environment(expected):
    """Verify a sweep's captured software identity before retaining its results."""
    cw.run_records.verify_environment(expected)


@contextmanager
def analysis_session():
    """Share the existing provenance capture across a batch of trace calls.

    Workbench's nested calls inherit one software identity. Check that identity
    again at the boundary so source edits during a run cannot be attached as
    if they were produced by one unchanged environment. Long batches of fits
    inside the session share one set of helper processes.
    """
    existing = _ANALYSIS_CAPTURE.get()
    if existing is not None:
        # The owning outer sweep performs the fresh environment verification.
        yield existing
        return
    from .pipelines._page_workers import helpers
    with cw.run_records.capture_inputs() as capture, helpers(pages=False):
        token = _ANALYSIS_CAPTURE.set(capture)
        try:
            yield capture
        finally:
            _ANALYSIS_CAPTURE.reset(token)
    verify_rhythm_environment(capture.environment)

def argument_group(action: str = "compare_periods") -> dict[str, dict[str, Any]]:
    """Detached, authoritative scientific settings accepted by an action."""
    description = cw.describe(action)
    if not description["ok"]:
        raise ValueError(description["error"])
    references = {key for item in description["params"]
                  for key in item.get("references", [])}
    return {row["key"]: deepcopy(row)
            for row in description.get("config_arguments", [])
            if row["key"] in references}

# Circadian Workbench is the authority for baseline removal. Discover its
# choices through the public configuration contract; omit only alternate
# spellings of an algorithm already present under its canonical name.
_WORKBENCH_CONFIG_SCHEMA = argument_group()
_DETREND_SPEC = _WORKBENCH_CONFIG_SCHEMA["period_detrend"]
_DETREND_ALLOWED = [*_DETREND_SPEC["allowed"], *_DETREND_SPEC["aliases"]]
_PREFERRED_DETREND_ORDER = (
    "none", "running_mean", "moving_average", "moving_median",
    "running_median", "median", "linear", "robust_linear", "robust",
    "huber", "first_difference", "first-difference", "difference", "diff",
    "lowess", "loess", "savitzky_golay", "savitzky-golay", "savgol",
    "cubic", "bicubic", "poly6", "polynomial", "poly3", "degree6",
    "kernel", "baseline", "amp_baseline", "amp&baseline",
    "asymmetric_least_squares", "asymmetric-least-squares", "asls", "als",
    "frequency",
)
DETREND_METHODS: tuple[str, ...] = tuple(
    [name for name in _PREFERRED_DETREND_ORDER if name in _DETREND_ALLOWED]
    + sorted(set(_DETREND_ALLOWED) - set(_PREFERRED_DETREND_ORDER))
)

#: Circadian Workbench's own defaults, read from its settings catalogue. Every
#: rhythm setting below is a view of one of these; none is chosen here.
WORKBENCH_DEFAULTS: dict[str, Any] = {
    row["key"]: deepcopy(row.get("default"))
    for row in cw.describe("estimate_period")["config_arguments"]
}

#: The detrend controls under this package's names, at Workbench's defaults.
DETREND_DEFAULTS: dict[str, Any] = {
    "detrend": WORKBENCH_DEFAULTS["period_detrend"],
    **{f"detrend_{name}": WORKBENCH_DEFAULTS[f"period_detrend_{name}"]
       for name in ("window_hours", "polynomial_degree", "min_valid_fraction", "bandwidth_hours",
                    "low_cut_hours", "high_cut_hours", "filter_order", "lowess_fraction",
                    "lowess_iterations", "asls_smoothness", "asls_asymmetry", "asls_iterations")},
}

#: The period controls under this package's names, at Workbench's defaults, plus
#: the three this package owns: ``workbench_config`` (any Workbench setting by
#: name), and the data-sufficiency gates ``min_observations`` and
#: ``min_cycles_for_confident_period``.
PERIOD_ANALYSIS_DEFAULTS: dict[str, Any] = {
    "period_search_hours": [WORKBENCH_DEFAULTS["period_min_hours"], WORKBENCH_DEFAULTS["period_max_hours"]],
    "period_methods": list(WORKBENCH_DEFAULTS["period_methods"]),
    "period_estimation_method": WORKBENCH_DEFAULTS["period_method"],
    "primary_rhythm_test": WORKBENCH_DEFAULTS["period_method"],
    "fixed_period_hours": WORKBENCH_DEFAULTS["period_hours"],
    "workbench_config": {},
    "jtk_periods": deepcopy(WORKBENCH_DEFAULTS["jtk_periods"]),
    "ejtk_permutations": WORKBENCH_DEFAULTS["ejtk_permutations"],
    "jtk_correction": WORKBENCH_DEFAULTS["jtk_correction"],
    "jtk_seed": WORKBENCH_DEFAULTS["jtk_seed"],
    "min_observations": 24,
    "min_cycles_for_confident_period": 3.0,
    "rhythmic_alpha": WORKBENCH_DEFAULTS["periodogram_alpha"],
}

#: Periods called circadian-like when no ``circadian_band_hours`` is given:
#: Workbench's standard period range, whatever range a run searches.
CIRCADIAN_BAND_HOURS: tuple[float, float] = (float(WORKBENCH_DEFAULTS["period_min_hours"]),
                                             float(WORKBENCH_DEFAULTS["period_max_hours"]))

#: Pairs of (this package's name, Workbench's name) for the settings above that
#: are one Workbench setting each; ``workbench_config`` wins over these.
LEGACY_WORKBENCH_KEYS: tuple[tuple[str, str], ...] = (
    ("fixed_period_hours", "period_hours"), ("period_estimation_method", "period_method"),
    ("period_methods", "period_methods"), ("rhythmic_alpha", "periodogram_alpha"),
    ("rhythmic_alpha", "jtk_alpha"), ("jtk_periods", "jtk_periods"),
    ("ejtk_permutations", "ejtk_permutations"), ("jtk_correction", "jtk_correction"),
    ("jtk_seed", "jtk_seed"), ("onset_off_hours", "onset_off_hours"),
    ("onset_on_hours", "onset_on_hours"), ("onset_threshold_percent", "onset_threshold_percent"),
    ("detrend", "period_detrend"),
    *((f"detrend_{name}", f"period_detrend_{name}") for name in (
        "window_hours", "polynomial_degree", "min_valid_fraction", "bandwidth_hours", "low_cut_hours",
        "high_cut_hours", "filter_order", "lowess_fraction", "lowess_iterations", "asls_smoothness",
        "asls_asymmetry", "asls_iterations")),
)

#: One option contract for every figure that performs a fresh period or rhythm
#: analysis. Unset (None) inherits the run's ``rhythms`` module setting, which
#: is Workbench's default unless the run chose otherwise.
CIRCADIAN_ANALYSIS_OPTION_DEFAULTS: dict[str, Any] = {
    "fit_method": None,
    "significance_method": None,
    "period_config": {},
    "period_min_hours": None,
    "period_max_hours": None,
    "rhythmic_alpha": None,
    "multiple_testing": "bh",
    "min_observations": 24,
    "min_cycles": 3.0,
    **{name: None for name in DETREND_DEFAULTS},
}
CIRCADIAN_ANALYSIS_OPTIONS: tuple[str, ...] = tuple(
    CIRCADIAN_ANALYSIS_OPTION_DEFAULTS
)

PERIOD_METHODS: dict[str, dict[str, Any]] = {
    str(entry["key"]): dict(entry)
    for entry in cw.call("period_methods").data["methods"]
}
SIGNIFICANCE_METHODS: tuple[str, ...] = tuple(
    key for key, entry in PERIOD_METHODS.items() if entry["gives_significance"]
)
#: Workbench's test for a rhythm beyond a slow reporter's own wandering. It
#: tests all cells of a recording together, so :func:`drift_tests` runs it and
#: the one-trace estimators cannot.
DRIFT_TEST = "drift"
DRIFT_TEST_LABEL = "Rhythm against slow drift"
DRIFT_TEST_ELSEWHERE = (
    "the slow-drift test reads all cells of a recording together, so it is available in the "
    "rhythms measurement, the cell trace grids and the image and video cell selection; "
    "choose another significance test here")
#: Every value a ``significance_method`` setting accepts.
RHYTHM_TESTS: tuple[str, ...] = (*SIGNIFICANCE_METHODS, DRIFT_TEST)
NORMALIZATION_METHODS: dict[str, dict[str, Any]] = {
    str(entry["key"]): dict(entry)
    for entry in cw.normalization_methods().data["methods"]
}

def sample_interval_minutes(hours: Sequence[float]) -> float:
    """Median positive sampling interval of one trace, in minutes."""
    ordered = np.sort(np.unique(np.asarray(hours, dtype=float)))
    differences = np.diff(ordered)
    positive = differences[np.isfinite(differences) & (differences > 0)]
    if positive.size == 0:
        raise ValueError("a rhythm trace needs at least two distinct times")
    return float(np.median(positive) * 60.0)

def cell_trace(hours: Sequence[float], values: Sequence[float], params: dict | None = None, *,
               name: str = "cell trace"):
    """One imaging trace for Workbench: its bin defaults to the frame interval.

    ``params['frame_interval_minutes']`` is the interval the recording's
    metadata reports; without it Workbench uses the timestamps' step.
    """
    interval = (params or {}).get("frame_interval_minutes")
    return cw.trace(hours, values, name=name, imaging=True,
                    frame_interval_minutes=None if interval is None else float(interval))


DEFAULT_DETREND_METHOD = DETREND_DEFAULTS["detrend"]


def rhythm_params(params: dict) -> dict:
    """``params`` with each setting under this package's name showing the value
    Workbench will use: a key in ``params['workbench_config']`` wins.

    The search band, estimator, alpha and detrend recorded beside a result then
    agree with the fit that produced it.
    """
    out = dict(params)
    given = dict(out.get("workbench_config") or {})
    if "period_min_hours" in given or "period_max_hours" in given:
        low, high = out["period_search_hours"]
        out["period_search_hours"] = [float(given.get("period_min_hours", low)),
                                      float(given.get("period_max_hours", high))]
    for ours, theirs in LEGACY_WORKBENCH_KEYS:
        if theirs in given and theirs != "jtk_alpha":
            out[ours] = deepcopy(given[theirs])
    return out


def selected_frame(hours: Sequence[float], values: Sequence[float]) -> cw.TraceData:
    """A cell trace in Circadian Workbench's public input shape."""
    return cw.TraceData(hours, values, name="cell trace")

def available_normalization_methods() -> list[dict[str, Any]]:
    """The installed workbench's normalisation keys, formulas and aliases."""

    return [dict(entry) for entry in NORMALIZATION_METHODS.values()]

def generate_benchmark_cases(design, profiles, *, partition, seed):
    """Generate known-truth cases through Workbench, retaining its run record.

    The pipeline owns candidate selection and confirmation access. This gateway
    adds no local waveform, noise, truth-eligibility or resampling formula.
    """
    if not hasattr(cw, "benchmark_cases"):
        raise RuntimeError("Installed Circadian Workbench lacks public benchmark_cases support")
    completed = cw.benchmark_cases(design, profiles, partition=partition, seed=seed)
    result = deepcopy(completed.data)
    result["workbench_run_record"] = deepcopy(completed.run_record)
    return result

def filter_methods():
    """Input-filter controls are declared by the scientific engine."""
    return deepcopy(cw.filter_methods())


def validate_trace_filter(filtering):
    """Canonical recipe shared by audit variants and main analysis rows."""
    if (not isinstance(filtering, dict) or not isinstance(filtering.get('method'), str)
            or filtering['method'] not in filter_methods()):
        raise ValueError('Choose an available input filter.')
    method = filtering['method']
    allowed = {'method'} if method == 'none' else {'method', 'window_points'}
    if set(filtering) - allowed:
        raise ValueError('Unknown input-filter settings.')
    if method == 'none':
        return {'method': 'none'}
    points = filtering.get('window_points')
    if isinstance(points, bool) or not isinstance(points, int) or not 3 <= points <= 101 or points % 2 == 0:
        raise ValueError('Filter window must be an odd sample count from 3 to 101.')
    return {'method': method, 'window_points': points}


def audit_input_filters(filtering=None, *, median_window_points=None):
    """Always retain unfiltered input; add only explicitly requested checks."""
    if median_window_points is not None:
        validate_trace_filter({'method': 'median', 'window_points': median_window_points})
    if filtering is None:
        filtering = [{'method': 'none'}]
        if median_window_points is not None:
            filtering.append({'method': 'median', 'window_points': median_window_points})
    if not isinstance(filtering, list):
        raise ValueError('Audit input filters must be a list of filter settings.')
    output = [{'method': 'none'}]
    for recipe in filtering:
        recipe = validate_trace_filter(recipe)
        if recipe not in output:
            output.append(recipe)
    return output


def audit_filter_key(recipe):
    return 'raw' if recipe['method'] == 'none' else f"{recipe['method']}_{recipe['window_points']}"


def audit_filter_label(recipe):
    if recipe['method'] == 'none':
        return 'None (unfiltered)'
    return f"{filter_methods()[recipe['method']]['label']} ({recipe['window_points']} samples)"


def filter_rhythm_trace(hours, values, filtering):
    """Filter through Workbench while retaining original positions and its run record."""
    filtering = dict(filtering)
    points = filtering.pop('window_points', None)
    if points is not None:
        if isinstance(points, bool) or not isinstance(points, int) or points < 3 or points % 2 == 0:
            raise ValueError('window_points must be an odd sample count of at least 3')
        interval = sample_interval_minutes(hours) / 60.0
        filtering.update(window_hours=points * interval, max_gap_hours=1.5 * interval,
                         min_observations=1)
    settings = {key: value for key, value in dict(filtering).items()
                if key in {"method", "window_hours", "max_gap_hours", "min_observations"}}
    completed = cw.filter_trace(hours, values, filtering=settings)
    return {**deepcopy(completed.data), "workbench_run_record": deepcopy(completed.run_record)}


def stretch_settings(value):
    """``best_stretch`` as Workbench settings: "5 days", "36 h", or a mapping with days or hours.

    None means the whole recording. A mapping also takes Workbench's own settings,
    such as ``period_min_hours`` and ``test``.
    """
    if value is None:
        return None
    if isinstance(value, str):
        import re
        found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(days?|d|hours?|h)\s*", value.lower())
        if not found:
            raise ValueError("best_stretch is a length such as '5 days' or '36 h'")
        value = {"days" if found[2].startswith("d") else "hours": float(found[1])}
    if not isinstance(value, dict) or ("days" in value) == ("hours" in value):
        raise ValueError("best_stretch needs a length: '5 days', '36 h', or a mapping with days or hours")
    from circadian_workbench import stretches

    settings = {key: item for key, item in value.items() if key != "days"}
    if "days" in value:
        if isinstance(value["days"], bool) or not isinstance(value["days"], (int, float)):
            raise ValueError("best_stretch days must be a number")
        settings["hours"] = 24.0 * value["days"]
    return stretches.check_stretch(settings)


def best_stretch(hours, values, stretch):
    """The most rhythmic stretch of one prepared trace, from Workbench, with its run record."""
    completed = cw.best_stretch(hours, values, stretch=stretch)
    return {**deepcopy(completed.data), "workbench_run_record_json": run_record_json(completed.run_record)}


def sampling_settings(value):
    """``timepoints`` as Workbench settings: "2 h", or a mapping with every_hours.

    None keeps every frame. A length alone averages all frames of each window;
    ``{"every_hours": 2, "method": "nearest"}`` takes one reading instead. A
    mapping also takes Workbench's first, tolerance_minutes and window_minutes,
    and ``min_present``, the share of its frames an average needs (default half).
    """
    if value is None:
        return None
    if isinstance(value, str):
        import re
        found = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:hours?|h)\s*", value.lower())
        if not found:
            raise ValueError("timepoints is a spacing such as '2 h', or a mapping with every_hours")
        value = {"every_hours": float(found[1])}
    if not isinstance(value, dict):
        raise ValueError("timepoints is a spacing such as '2 h', or a mapping with every_hours")
    from circadian_workbench import timepoints

    settings = {"method": "average", **value}
    present = settings.pop("min_present", .5)
    if isinstance(present, bool) or not isinstance(present, (int, float)) or not 0 <= present <= 1:
        raise ValueError("timepoints min_present must be from 0 to 1")
    settings = timepoints.check_timepoints(settings)
    if isinstance(settings["first"], str):
        raise ValueError("timepoints first must be hours on the recording's clock")
    return {**settings, "min_present": float(present)}


def sample_trace(hours, values, sampling):
    """One trace read as ``sampling`` asks. ``hours`` is the recording's whole clock."""
    from circadian_workbench import timepoints

    settings = {key: item for key, item in sampling.items() if key != "min_present"}
    return timepoints.sample_values(hours, values, settings, min_present=sampling["min_present"])


def sampled_params(params, hours, sampling):
    """The same analysis for a sampled trace: the baseline stays as stiff per hour as on every frame.

    Workbench is told the spacing, so its bin matches it even beyond the 3 h a bin
    is otherwise limited to. Every reading is already on a timepoint and is kept as it is.
    """
    from circadian_workbench import timepoints

    step, every = float(np.median(np.diff(np.asarray(hours, float)))), sampling["every_hours"]
    given = dict(params.get("workbench_config") or {})
    return {**params, "detrend_asls_smoothness": timepoints.same_stiffness(params["detrend_asls_smoothness"], step, every),
            "workbench_config": {"bin_minutes": min(60. * every, 180.), **given, "timepoints": {"every_hours": every}}}


def remove_baseline(hours, values, params):
    """A trace on an even clock minus its baseline. Gaps are bridged to fit it, and stay blank."""
    from circadian_workbench import timepoints

    hours, values = np.asarray(hours, float), np.asarray(values, float)
    bridged = timepoints.bridge_gaps(values)
    covered, out = np.isfinite(bridged), np.full(values.shape, np.nan)
    if covered.sum() >= 2:
        out[covered] = np.asarray(detrend_trace(hours[covered], bridged[covered], params)["values"], float)
    out[~np.isfinite(values)] = np.nan
    return out


def add_traces(rows):
    """Traces of one recording added together, never divided, and how many were present each time."""
    from circadian_workbench import timepoints

    return timepoints.add_traces(rows)


def frame_window_mean(values, frames, window: int):
    """Workbench's moving mean over ``window`` consecutive native frames.

    The frame index is the clock: the window spans ``window - 1`` frames, a
    step of more than one frame splits the trace, and a frame needs every
    frame of its window to keep a value.
    """
    if window == 1:
        return np.where(np.isfinite(values), np.asarray(values, float), np.nan)
    # The module function, not the recorded action: this runs once per cell
    # and measurement, and the measurement's own record covers it.
    from circadian_workbench import trace_filters

    filtered = trace_filters.filter_trace(
        np.asarray(frames, float), np.asarray(values, float),
        filtering={"method": "mean", "window_hours": float(window - 1),
                   "max_gap_hours": 1.0, "min_observations": int(window)})
    return np.asarray([np.nan if value is None else value for value in filtered["values"]], float)


def restore_rhythm_fit(hours, values, fitted, params):
    """Restore the native analysis baseline through Workbench's display API."""
    options = detrend_settings(params)
    settings = {key.removeprefix('detrend_'): value for key, value in options.items()}
    settings['method'] = settings.pop('detrend')
    restore = getattr(cw.display_values, 'restore_baseline', None)
    if restore is None:
        raise ValueError('Update Circadian Workbench to enable saved model baseline restoration')
    return restore(hours, values, fitted, **settings)


def test_fft_components(hours, detrended_values, periods_hours, **settings):
    """Use Workbench's conditional, block-surrogate component test."""
    return _test_components(
        hours, detrended_values, periods_hours, **settings
    )

def benchmark_score_interval(units, *, confidence, bounds):
    """Uncertainty for declared independent simulation units, computed by Workbench."""
    completed = cw.bounded_mean_interval(units, confidence=confidence, bounds=bounds)
    return {**deepcopy(completed.data), "workbench_run_record": deepcopy(completed.run_record)}

def rhythm_timing_summary(records, *, independent_units=False, settings=None):
    """Keep comparable cell offsets and independent biological samples separate."""
    completed = cw.rhythm_timing_summary(records, independent_units=independent_units, settings=settings)
    return {**deepcopy(completed.data), "workbench_version": WORKBENCH_VERSION,
            "workbench_run_record": deepcopy(completed.run_record)}

def rhythm_pair_timing(reference, target, *, settings=None):
    """Use public Workbench period comparability and observed relative timing."""
    completed = cw.rhythm_pair_timing(reference, target, settings=settings)
    return {**deepcopy(completed.data), "workbench_version": WORKBENCH_VERSION,
            "workbench_run_record": deepcopy(completed.run_record)}

def rhythm_window_comparison(reference, target, *, settings=None):
    """Direct native component comparisons across independently analysed windows."""
    completed = cw.rhythm_window_comparison(reference, target, settings=settings)
    return {**deepcopy(completed.data), "workbench_version": WORKBENCH_VERSION,
            "workbench_run_record": deepcopy(completed.run_record)}

def rhythm_detection_agreement(records, *, independent_units=False, confidence=.95,
                               sample_method="none", permutations=9999, seed=20260910):
    """Public binary-detection statistics; never fit, threshold or re-correct traces."""
    completed = cw.detection_agreement(records, independent_units=independent_units,
        confidence=confidence, sample_method=sample_method, permutations=permutations, seed=seed)
    return {**deepcopy(completed.data), "workbench_version": WORKBENCH_VERSION,
            "workbench_run_record": deepcopy(completed.run_record)}

def omit_rhythm_intervals(hours, values, intervals):
    """Mask declared closed time intervals through Workbench, preserving original rows."""
    completed = cw.filter_trace(hours, values, filtering={"method": "none", "omit_intervals_hours": intervals})
    return {**deepcopy(completed.data), "workbench_run_record": deepcopy(completed.run_record)}

def adjust_pvalues(values: Sequence[float], correction: str) -> np.ndarray:
    """Correct one p-value family through Workbench's public statistics API."""
    raw = np.asarray(values, dtype=float)
    adjusted = cw.statistics.adjust_pvalues(raw, correction)
    return np.asarray(adjusted, dtype=float)

def resolve_significance_method(method: str, significance_method: str | None = None) -> str:
    """Name the statistical test separately when the period fitter has none."""
    if method not in PERIOD_METHODS:
        raise ValueError(f"unknown period method {method!r}")
    selected = significance_method or (method if method in SIGNIFICANCE_METHODS else "lomb")
    if selected not in RHYTHM_TESTS:
        raise ValueError(
            f"{selected!r} cannot test rhythmicity; choose " + ", ".join(RHYTHM_TESTS))
    return selected


def rhythm_test_label(key: str) -> str:
    return DRIFT_TEST_LABEL if key == DRIFT_TEST else PERIOD_METHODS[key]["label"]


def drift_tests(traces: dict, params: dict) -> dict:
    """Workbench's drift test on every cell of one recording, together.

    ``traces`` maps a cell to its ``(hours, values)``, one value per frame. Give
    all the recording's cells: the drift is learned from them, so a cell's
    p-value depends on which cells are in the call. Returns ``{cell: row}`` with
    ``p_value``, ``status``, ``reason`` and Workbench's rough ``period_hours``.
    P-values are uncorrected; the caller corrects its own family.
    """
    if not traces:
        return {}
    clock = np.unique(np.concatenate([np.asarray(hours, float) for hours, _ in traces.values()]))
    config = {"bin_minutes": sample_interval_minutes(clock),
              "jtk_seed": params.get("jtk_seed", PERIOD_ANALYSIS_DEFAULTS["jtk_seed"]),
              "jtk_alpha": float(params.get("rhythmic_alpha", PERIOD_ANALYSIS_DEFAULTS["rhythmic_alpha"])),
              **deepcopy(dict(params.get("workbench_config") or {})), "jtk_correction": "none"}
    recordings = []
    for name, (hours, values) in traces.items():
        row = np.full(clock.size, np.nan)
        row[np.searchsorted(clock, np.asarray(hours, float))] = np.asarray(values, float)
        recordings.append({"trace": {"hours": clock.tolist(), "name": str(name),
                                     "values": [float(v) if np.isfinite(v) else None for v in row]}})
    try:
        completed = cw.call("rhythmicity", recordings=recordings, config=config,
                            rhythmicity_method=DRIFT_TEST)
    except (ValueError, cw.WorkbenchError) as error:
        if "drift" not in cw_rhythmicity_methods():
            raise RuntimeError(
                f"the installed Circadian Workbench {WORKBENCH_VERSION} has no slow-drift test; "
                "install a version with rhythmicity(method='drift') or choose another "
                "significance_method") from error
        raise
    # One record covers the call and holds every trace, so only the first cell carries it.
    first = next(iter(traces))
    shared = json.dumps({"recorded_with_cell": str(first)})
    return {name: {**row, "workbench_run_record_json": (
                run_record_json(completed.run_record) if name == first else shared)}
            for name, row in zip(traces, completed.data["rows"], strict=True)}


def cw_rhythmicity_methods() -> tuple[str, ...]:
    from circadian_workbench import rhythm_detection
    return tuple(rhythm_detection._METHODS)

# Public statistical modules, owned and tested by Circadian Workbench.
statistics = cw.statistics
group_contrasts = cw.group_contrasts
association = cw.association
sample_contrasts = cw.sample_contrasts
spatial_permutation = cw.spatial_permutation
segmented_regression = cw.segmented_regression
population, call = cw.population, cw.call
PUBLIC_API_VERSION = cw.PUBLIC_API_VERSION
from ._workbench.options import (
    resolve_analysis_options, scientific_options, detrend_settings, workbench_config,
)
from ._workbench.processing import (
    _processed_trace_in_input_time, normalize_trace, detrend_trace, scale_detrended,
)
from ._workbench.descriptive import (
    daily_measures, daily_profile_metrics, cosinor, descriptive_cosinor_fitted_values, phase_summary, _number_or_nan, _daily_summary, nonparametric, fft_nlls_fitted_values,
)
from ._workbench.estimates import (
    estimate_trace, estimate_one, lomb_periodogram, estimate_grouped_rhythms,
)

phases, channels = cw.phases, cw.channels
cosine_fit_batch = cw.batch_periods.cosine_fit_batch


def surrogate(values, model, generator):
    """Construct the unchanged seeded rhythm null in Circadian Workbench."""
    return cw.null_models.surrogate(values, model, generator)


def cycle_profile(phases, values, positions):
    return cw.display_values.cycle_profile(phases,values,positions)


def peak_fraction(profile, positions):
    return cw.display_values.peak_fraction(profile,positions)


def cycle_fraction(timing, period):
    return cw.display_values.cycle_fraction(timing,period)


def circular_range(hours, period):
    return cw.display_values.circular_range(hours,period)


def peak_aligned_summary(traces,peaks,*,period_hours,bins=24):
    return cw.display_values.peak_aligned_summary(traces,peaks,period_hours=period_hours,bins=bins)

contact_statistics = cw.contact_statistics


def weighted_cycle_vector(hours, weights, *, period_hours):
    return cw.display_values.weighted_cycle_vector(hours, weights, period_hours=period_hours)
