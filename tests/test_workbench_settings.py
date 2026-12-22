"""Circadian Workbench owns every rhythm setting; this package passes them on.

Four promises, each checked here: every Workbench setting given by name
reaches Workbench unchanged; a result through this package equals the same
call made on Workbench directly, at default and non-default settings; an
imaging trace's bin is the recording's frame interval; and the three-frame
mean is the same numbers it was before it moved to Workbench.
"""
from __future__ import annotations

from copy import deepcopy
import json

import numpy as np
import pytest

import circadian_workbench as cw
from pymicroglia import workbench

NON_DEFAULT = {"period_min_hours": 20.0, "period_max_hours": 28.0, "bin_minutes": 60,
               "period_detrend": "linear", "periodogram_alpha": .05}


def _params(config=None, **extra):
    return {**workbench.PERIOD_ANALYSIS_DEFAULTS, **workbench.DETREND_DEFAULTS,
            "workbench_config": dict(config or {}), **extra}


def _trace(step_hours=.5, length=120.):
    hours = np.arange(0., length, step_hours)
    return hours, 10 + np.cos(2 * np.pi * (hours - 3) / 23.4) + .05 * np.sin(hours * 1.7)


def test_no_rhythm_default_is_chosen_here():
    defaults = {row["key"]: row.get("default")
                for row in cw.describe("estimate_period")["config_arguments"]}
    assert workbench.PERIOD_ANALYSIS_DEFAULTS["period_search_hours"] == [
        defaults["period_min_hours"], defaults["period_max_hours"]]
    assert workbench.PERIOD_ANALYSIS_DEFAULTS["primary_rhythm_test"] == defaults["period_method"]
    assert workbench.PERIOD_ANALYSIS_DEFAULTS["rhythmic_alpha"] == defaults["periodogram_alpha"]
    assert workbench.DETREND_DEFAULTS["detrend"] == defaults["period_detrend"]
    # Left at their defaults, the package's own names add nothing to the config.
    hours, _ = _trace()
    assert workbench.workbench_config(_params(), hours) == {
        key: value for key, value in cw.call("normalize_config", config={}).data.items()
        if key != "bin_minutes"}


def test_every_workbench_key_passes_through(monkeypatch):
    """A sentinel for each Workbench setting arrives at Workbench as given."""
    keys = [row["key"] for row in cw.describe("estimate_period")["config_arguments"]]
    sentinel = {key: f"<{key}>" for key in keys}
    seen = {}

    def capture(action, **kwargs):
        assert action == "normalize_config"
        seen.update(kwargs["config"])
        return type("Done", (), {"data": dict(kwargs["config"])})()

    monkeypatch.setattr(workbench.cw, "call", capture)
    hours, _ = _trace()
    resolved = workbench.workbench_config(_params(sentinel), hours)
    for key in keys:
        assert seen[key] == sentinel[key]
        assert resolved[key] == sentinel[key]


def test_workbench_settings_win_over_the_package_names():
    hours, _ = _trace()
    params = _params({"period_min_hours": 21.0, "period_detrend": "linear"},
                     period_search_hours=[16.0, 32.0], detrend="asymmetric_least_squares")
    config = workbench.workbench_config(params, hours)
    assert config["period_min_hours"] == 21.0
    assert config["period_max_hours"] == 32.0
    assert config["period_detrend"] == "linear"
    shown = workbench.rhythm_params(params)
    assert shown["period_search_hours"] == [21.0, 32.0]
    assert shown["detrend"] == "linear"


@pytest.mark.parametrize("settings", [None, NON_DEFAULT], ids=["default", "non-default"])
def test_period_equals_workbench_called_directly(settings):
    hours, values = _trace()
    forwarded = workbench.estimate_one(hours, values, _params(settings), "lomb",
                                       capture_details=True)
    native = cw.trace(hours, values, name="cell trace", imaging=True).period(
        "lomb", settings=deepcopy(settings) or None).data["row"]
    assert native["status"] == "ok"
    for field in ("period_hours", "phase_hours", "p_value", "goodness_of_fit", "significant"):
        assert forwarded[field] == native[field]


@pytest.mark.parametrize("settings", [None, NON_DEFAULT], ids=["default", "non-default"])
def test_detrend_equals_workbench_called_directly(settings):
    hours, values = _trace()
    forwarded = workbench.detrend_trace(hours, values, _params(settings))
    method = (settings or {}).get("period_detrend", workbench.DETREND_DEFAULTS["detrend"])
    native = cw.trace(hours, values, name="cell trace", imaging=True).detrend(
        method, settings=deepcopy(settings) or None)
    assert forwarded["workbench_processed_trace"] == native.data["processed_trace"]


@pytest.mark.parametrize("settings", [None, NON_DEFAULT], ids=["default", "non-default"])
def test_cosinor_equals_workbench_called_directly(settings):
    hours, values = _trace()
    forwarded = workbench.cosinor(hours, values, 24.0, settings=settings)
    native = cw.trace(hours, values, name="cell trace", imaging=True).fit_cosinor(
        24.0, settings=settings).data
    assert forwarded["cosinor_amplitude"] == native["amplitude"]
    assert forwarded["cosinor_peak_hour"] == native["acrophase_hours"]
    assert forwarded["cosinor_p_value"] == native["p_value"]


def test_compatibility_package_reaches_workbench():
    hours, values = _trace()
    preset = cw.period_settings("fft_nlls", "biodare2_compatible", {})
    forwarded = workbench.estimate_one(hours, values, _params(preset), "fft_nlls")
    native = cw.trace(hours, values, name="cell trace", imaging=True).period(
        "fft_nlls", settings=deepcopy(preset)).data["row"]
    assert forwarded["period_hours"] == native["period_hours"]


def _bin(estimate):
    return json.loads(estimate["workbench_run_record_json"])["inputs"]["config"]["bin_minutes"]


@pytest.mark.parametrize("minutes", [20.0, 30.0, 60.0])
def test_imaging_bin_is_the_metadata_frame_interval(minutes):
    # Timestamps every 15 min; the metadata's frame interval decides the bin.
    hours, values = _trace(step_hours=.25)
    found = workbench.estimate_one(hours, values, _params(frame_interval_minutes=minutes), "lomb")
    assert _bin(found) == minutes
    chosen = workbench.estimate_one(
        hours, values, _params({"bin_minutes": 90}, frame_interval_minutes=minutes), "lomb")
    assert _bin(chosen) == 90


def test_bin_without_a_frame_interval_is_the_timestamp_step():
    hours, values = _trace(step_hours=.25)
    assert _bin(workbench.estimate_one(hours, values, _params(), "lomb")) == 15.0


def test_cell_period_pipeline_passes_settings_and_frame_interval(monkeypatch):
    from pymicroglia import tracing

    seen = {}

    def capture(trace, **kwargs):
        seen.update(kwargs, trace=trace)
        return "done"

    monkeypatch.setattr(workbench.cw, "run_period_pipeline", capture)
    frames = np.ones((6, 4, 4))
    cell = np.zeros((4, 4), bool)
    cell[1:3, 1:3] = True
    ring = ~cell
    assert tracing.run_cell_period_pipeline(
        frames, cell, ring, hours=np.arange(6.), workbench_settings=NON_DEFAULT,
        frame_interval_minutes=20.0, method="fft_nlls") == "done"
    assert seen["settings"] == NON_DEFAULT
    assert seen["method"] == "fft_nlls"
    assert "period_range" not in seen and "bin_minutes" not in seen
    assert seen["trace"].trace_data.frame_interval_minutes == 20.0


def _old_centered_frame_mean(source, indices, window):
    """The three-frame mean as this package computed it before it moved."""
    result = np.full(source.shape, np.nan, dtype=float)
    radius = window // 2
    for center in range(radius, len(source) - radius):
        start, stop = center - radius, center + radius + 1
        segment = source[start:stop]
        if np.isfinite(segment).all() and np.all(np.diff(indices[start:stop]) == 1):
            result[center] = float(np.mean(segment))
    return result


@pytest.mark.parametrize("window", [1, 3, 5, 9])
def test_frame_mean_is_unchanged_by_the_move(window):
    from pymicroglia.measure.signal import centered_frame_mean

    generator = np.random.default_rng(20261222)
    frames = np.cumsum(generator.choice([1, 1, 1, 1, 2, 3], size=300))
    values = generator.normal(100., 15., size=300)
    values[generator.choice(300, 25, replace=False)] = np.nan
    values[7] = np.inf
    new = centered_frame_mean(values, frames, window=window)
    old = _old_centered_frame_mean(values, frames, window)
    np.testing.assert_array_equal(np.isnan(new), np.isnan(old))
    np.testing.assert_array_equal(new[np.isfinite(new)], old[np.isfinite(old)])


def test_controls_pass_workbench_settings_and_frame_interval(monkeypatch):
    import inspect

    from pymicroglia import controls

    parameters = inspect.signature(controls.run_controls).parameters
    assert "workbench_settings" in parameters
    assert not {"ls_pmin", "ls_pmax"} & set(parameters)
    assert parameters["ls_rhythmic"].default is None
    assert controls.DEFAULT_RHYTHMIC_POWER == __import__(
        "auto_organotypic.rhythm", fromlist=["DEFAULT_RHYTHMIC_POWER"]).DEFAULT_RHYTHMIC_POWER


def test_single_cell_and_bioluminescence_offer_workbench_settings():
    import inspect

    from pymicroglia.pipelines import bioluminescence, dluc_single_cell

    for function in (bioluminescence.run, dluc_single_cell.run):
        parameters = inspect.signature(function).parameters
        assert "workbench_settings" in parameters
        assert not {"ls_pmin", "ls_pmax", "ls_n"} & set(parameters)


def test_a_detrend_ignores_the_component_test_name():
    """The FFT component test is not a Workbench period method; a detrend reads none."""
    hours, values = _trace()
    params = {"detrend": "asymmetric_least_squares", "primary_rhythm_test": "fft_component",
              "period_methods": ["fft_nlls"]}
    with workbench.analysis_session():
        result = workbench.detrend_trace(hours, values, params)
    assert result["method"] == "asymmetric_least_squares"
