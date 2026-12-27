"""best_stretch: opt in, any length, and the same stretch whichever way it is reached."""

import json

import numpy as np
import pandas as pd
import pytest

from pymicroglia import workbench
from pymicroglia.figure_tables import all_cell_traces
from pymicroglia.measure import signal
from pymicroglia.measure.modules import rhythms

METRIC = signal.DEFAULT_REPORTER_METRIC


def cells(frames=480):
    """Cell 1 cycles only on days 4 to 9, cell 2 never does, cell 3 is tracked for two days."""
    rng, hours, parts = np.random.default_rng(5), np.arange(frames) * .5, []
    for identity in (1, 2, 3):
        light = 1000 + rng.normal(0, 5, frames)
        if identity == 1:
            light += np.where((hours >= 96) & (hours < 216), 30 * np.cos(2 * np.pi * hours / 24), 0)
        if identity == 3:
            light[96:] = np.nan
        parts.append(pd.DataFrame({"identity": identity, "frame_index": np.arange(frames), "hours": hours, METRIC: light}))
    return pd.concat(parts, ignore_index=True)


def resolved(**chosen):
    return workbench.resolve_analysis_options(rhythms.DEFAULTS, {
        **workbench.CIRCADIAN_ANALYSIS_OPTION_DEFAULTS, "fit_method": "fft_nlls", "detrend": "robust_linear",
        "multiple_testing": "none", "rhythmic_alpha": .05, "period_min_hours": 2., "period_max_hours": 48., **chosen}.get)


def run(stretch, ids=(1, 2, 3), view="detrended", component=True, **more):
    chosen = {} if component else {"significance_method": "lomb"}
    return all_cell_traces.trace_data(cells(), [METRIC], list(ids), resolved(**chosen), view, "none", {},
                                      fft_component_test=component, component_surrogates=39,
                                      stretch=workbench.stretch_settings(stretch), **more)


@pytest.mark.parametrize("value,hours", [("5 days", 120), ("1 day", 24), ("36 h", 36), ("2.5d", 60), ({"days": 6}, 144), ({"hours": 50}, 50)])
def test_a_length_can_be_written_the_way_it_is_said(value, hours):
    if hours < 30:
        with pytest.raises(ValueError, match="at least one cycle"):
            workbench.stretch_settings(value)
    else:
        assert workbench.stretch_settings(value)["hours"] == hours


@pytest.mark.parametrize("value", ["five days", 5, {}, {"days": 5, "hours": 120}, {"days": "5"}, {"days": 5, "span": 1}])
def test_an_unclear_length_is_refused(value):
    with pytest.raises(ValueError):
        workbench.stretch_settings(value)
    assert workbench.stretch_settings(None) is None


@pytest.mark.parametrize("component", [True, False])
@pytest.mark.parametrize("view", ["detrended", "raw"])
def test_only_the_rhythmic_days_are_drawn_and_tested(view, component):
    points, tests = run("5 days", ids=(1, 3), view=view, component=component)
    row = tests[tests.identity.eq(1)].iloc[0]
    assert abs(row.stretch_start_hours - 96) <= 4 and row.stretch_end_hours - row.stretch_start_hours == 120
    assert row.period_hours == pytest.approx(24, abs=.5) and row.rhythm_status == "rhythmic"
    assert row.observations == 240
    drawn = points[points.identity.eq(1)]
    assert len(drawn) == 240 and drawn.hours.min() == 0 and drawn.hours.max() == 119.5
    source = cells().query("identity == 1").set_index("frame_index")[METRIC]
    np.testing.assert_array_equal(drawn.raw_value, source.loc[drawn.frame_index])
    short = tests[tests.identity.eq(3)].iloc[0]
    assert short.rhythm_status == "unknown" and "shorter than 120 h" in short.reason


def test_the_baseline_is_removed_before_the_stretch_is_cut():
    whole, _ = run(None, ids=(1,))
    part, _ = run("5 days", ids=(1,))
    np.testing.assert_allclose(part.processed_value, whole.set_index("frame_index").processed_value.loc[part.frame_index])


def test_the_test_that_allows_for_the_search_gives_the_verdict_when_asked():
    _, tests = run({"days": 5, "test": "red_noise", "surrogates": 99}, ids=(1, 2))
    assert tests.rhythm_status.tolist() == ["rhythmic", "not rhythmic"]
    assert set(tests.significance_method) == {"best_stretch_red_noise"}
    assert tests.p_value.tolist() == tests.stretch_p_value.tolist()
    assert json.loads(tests.stretch_settings_json[0])["surrogates"] == 99


def test_workers_give_the_same_stretches():
    with workbench.analysis_session():
        one, two = (run("5 days", ids=(1, 2), workers=workers) for workers in (1, 2))
    pd.testing.assert_frame_equal(one[0], two[0])
    assert one[1].stretch_start_hours.tolist() == two[1].stretch_start_hours.tolist()
    assert one[1].p_value.tolist() == two[1].p_value.tolist()


def test_nothing_changes_unless_it_is_asked_for():
    from pymicroglia.visualisation.figures import load
    assert next(o.default for o in load()["all_cell_trace_grid"].options if o.name == "best_stretch") is None
    _, tests = run(None, ids=(1,))
    assert not [name for name in tests if name.startswith("stretch_")] and tests.observations[0] == 480


def test_the_figure_says_what_it_shows(tmp_path):
    from pymicroglia.figure_tables.actions import draw
    folder = tmp_path / "run" / "measure" / "movie"
    folder.mkdir(parents=True)
    cells().to_csv(folder / "cell_frame.csv", index=False)
    (tmp_path / "run" / "manifest.json").write_text(json.dumps({"movies": [{"stem": "movie", "modules": []}]}))
    draw("all_cell_trace_grid", tmp_path / "run", stem="movie", best_stretch="5 days", component_surrogates=39,
         output_dir=tmp_path / "out")
    settings = json.loads(pd.read_csv(next((tmp_path / "out").rglob("*settings.csv"))).settings_json[0])
    assert "most rhythmic 5 days" in settings["title"] and "does not allow for that choice" in settings["claim"]
    assert settings["xlim"] == [0, 120] and "from 9" in settings["identity_annotations"]["1"]
