"""Named light measures, the background-removed default, and the slow-drift test."""

import json

import numpy as np
import pandas as pd
import pytest

from pymicroglia import workbench
from pymicroglia.figure_tables import all_cell_traces
from pymicroglia.measure import signal
from pymicroglia.measure.context import MeasurementContext, Scale
from pymicroglia.measure.modules import rhythms
from pymicroglia.measure.modules.expanded_intensity import measure as measure_bigger
from pymicroglia.measure.modules.intensity import measure

needs_drift = pytest.mark.skipif("drift" not in workbench.cw_rhythmicity_methods(),
                                 reason="the installed Circadian Workbench has no slow-drift test")


def recording(frames=48, glow=50.0, light=4000.0):
    """One cell whose light never changes while its outline breathes daily over a glowing field."""
    side = np.round(10 + 4 * np.cos(2 * np.pi * np.arange(frames) / 48)).astype(int)
    labels, raw = np.zeros((frames, 60, 60), np.uint16), np.full((frames, 60, 60), glow)
    for frame, width in enumerate(side):
        window = (frame, slice(20, 20 + width), slice(20, 20 + width))
        labels[window] = 1
        raw[window] += light / width ** 2
    return labels, raw, side ** 2.0


def cells(**kwargs):
    labels, raw, area = recording(**kwargs)
    return measure(MeasurementContext(stem="t", labels=labels, raw=raw, scale=Scale(30.0),
                                      identities=[1]))["intensity"], area


def test_steady_light_under_a_changing_outline():
    table, area = cells()
    np.testing.assert_allclose(table.corrected_integrated_density, 4000.0)
    np.testing.assert_allclose(table.size_removed_integrated_density, 4000.0)
    np.testing.assert_allclose(table.integrated_density, 4000.0 + 50.0 * area)
    np.testing.assert_allclose(table.corrected_mean, 4000.0 / area)
    np.testing.assert_allclose(table.corrected_integrated_density_mean3[1:-1], 4000.0)


def test_size_removed_takes_off_only_the_part_that_follows_size():
    rng = np.random.default_rng(0)
    area, own = rng.normal(100, 10, 200), rng.normal(0, 5, 200)
    out = signal.remove_outline_size(500 + 3 * area + own, area)
    assert abs(np.corrcoef(out, area)[0, 1]) < 1e-9
    assert out.mean() == pytest.approx((500 + 3 * area + own).mean())
    constant = signal.remove_outline_size(own, np.full(200, 7.0))
    np.testing.assert_array_equal(constant, own)
    gap = own.copy()
    gap[3] = np.nan
    assert np.isnan(signal.remove_outline_size(gap, area)[3])


def test_names_resolve_and_the_default_is_background_removed_total():
    assert signal.DEFAULT_REPORTER_METRIC == "corrected_expanded_integrated_density_mean3"
    settings = signal.resolve_light_settings({
        "metrics": ["per_pixel", "area_px", "turnover_index:total"], "reporter_metric": "total_with_background",
        "map_summary": "total"})
    assert settings == {"metrics": ["corrected_mean_mean3", "area_px", "turnover_index:corrected_expanded_integrated_density_mean3"],
                        "reporter_metric": "integrated_density_mean3", "map_summary": "total"}
    own_mean = signal.resolve_light_settings({"metrics": ["total"], "preprocessing": {"mean_frames": 3}})
    assert own_mean["metrics"] == ["corrected_expanded_integrated_density"]
    with pytest.raises(ValueError, match="per_pixel"):
        signal.light_measure("brightness")


def test_older_tables_gain_missing_measures_without_bridging_gaps_or_cells():
    table = pd.DataFrame({"identity": [1] * 5 + [2] * 3, "frame_index": [0, 1, 2, 4, 5, 6, 7, 8],
                          "corrected_integrated_density": [1., 2, 3, 4, 5, 60, 70, 80],
                          "area_px": [1., 2, 1, 2, 1, 5, 5, 5]})
    out = signal.add_light_measures(table)
    nan = np.nan
    np.testing.assert_allclose(out.corrected_integrated_density_mean3, [nan, 2, nan, nan, nan, nan, 70, nan])
    assert "integrated_density_mean3" not in out
    lean = signal.add_light_measures(table, wanted={"area_px"})
    assert "size_removed_integrated_density" not in lean and "corrected_integrated_density_mean3" not in lean


def test_the_default_catches_light_that_spills_over_the_edge_and_only_that():
    labels, raw, _ = recording(frames=6)
    blurred = raw.copy()
    edge = (np.arange(60) >= 18) & (np.arange(60) < 20)
    blurred[:, edge, 20:26] += 7.0
    context = MeasurementContext(stem="t", labels=labels, raw=blurred, scale=Scale(30.0), identities=[1])
    np.testing.assert_allclose(measure(context)["intensity"].corrected_integrated_density, 4000.0)
    np.testing.assert_allclose(measure_bigger(context)["expanded_intensity"].corrected_expanded_integrated_density,
                               4000.0 + 7.0 * 2 * 6)


def test_a_run_without_the_bigger_outline_falls_back_only_for_the_default():
    metric, old = signal.DEFAULT_REPORTER_METRIC, {"corrected_integrated_density", "area_px"}
    drawn = "corrected_integrated_density_mean3"
    assert signal.available_light(["area_px", metric, "turnover_index:" + metric], old) == ["area_px", drawn, "turnover_index:" + drawn]
    assert signal.available_light(metric, old | {"corrected_expanded_integrated_density"}) == metric
    assert signal.available_light(metric, {"area_px"}) == metric


def test_the_page_fills_in_the_measures_of_an_older_run_and_leaves_its_file_alone(tmp_path):
    from pymicroglia.ui.exploration_data import read_rows

    table, area = cells(frames=12)
    path = tmp_path / "cell_frame.csv"
    older = [c for c in table if not c.endswith("_mean3") and not c.startswith("size_removed")]
    table[older].assign(area_px=area).to_csv(path, index=False)
    saved = path.read_bytes()
    opened = pd.DataFrame(read_rows(path))
    for column in ("corrected_integrated_density_mean3", "corrected_mean_mean3"):
        np.testing.assert_allclose(pd.to_numeric(opened[column]), table[column])
    np.testing.assert_allclose(pd.to_numeric(opened.size_removed_integrated_density), 4000.0)
    assert path.read_bytes() == saved


def test_tiles_measure_each_light_measure_like_the_table(tmp_path):
    import tifffile
    from pymicroglia.visualisation.cell_tiles import cell_tiles

    labels, raw, _ = recording(frames=6)
    raw = np.round(raw * 16).astype(np.uint16)
    tifffile.imwrite(tmp_path / "raw.tif", raw, imagej=True, metadata={"axes": "TYX"})
    tifffile.imwrite(tmp_path / "labels.tif", labels, imagej=True, metadata={"axes": "TYX"})
    context = MeasurementContext(stem="t", labels=labels, raw=raw, scale=Scale(30.0), identities=[1])
    table = measure(context)["intensity"].merge(measure_bigger(context)["expanded_intensity"], on=["identity", "frame_index"])
    for name, chosen in signal.LIGHT_MEASURES.items():
        tile = cell_tiles(tmp_path / "raw.tif", tmp_path / "labels.tif", frame_interval_h=.5, light_measure=name)[0]
        np.testing.assert_allclose(tile.trace[1], table[chosen.column])
        assert tile.provenance["light_measure"] == name


def population(cells=12, frames=200):
    rng, hours, parts = np.random.default_rng(3), np.arange(frames) * .5, []
    for identity in range(1, cells + 1):
        wander = np.zeros(frames)
        for step in range(1, frames):
            wander[step] = .97 * wander[step - 1] + rng.normal()
        light = 1000 + 5 * wander + (identity % 2) * 120 * np.cos(2 * np.pi * hours / 24)
        parts.append(pd.DataFrame({"identity": identity, "frame_index": np.arange(frames), "hours": hours,
                                   "corrected_expanded_integrated_density": light}))
    return signal.add_light_measures(pd.concat(parts, ignore_index=True))


def resolved():
    return workbench.resolve_analysis_options(rhythms.DEFAULTS, {
        **workbench.CIRCADIAN_ANALYSIS_OPTION_DEFAULTS, "fit_method": "lomb", "significance_method": "drift",
        "multiple_testing": "none", "rhythmic_alpha": .05, "period_config": {"drift_draws": 199}}.get)


@needs_drift
def test_grid_drift_test_uses_the_whole_recording_even_when_a_few_cells_are_drawn():
    frame, metric = population(), signal.DEFAULT_REPORTER_METRIC
    _, everyone = all_cell_traces.trace_data(frame, [metric], list(range(1, 13)), resolved(), "raw", "none", {})
    assert (everyone.rhythm_status[everyone.identity % 2 == 1] == "rhythmic").all()
    assert (everyone.significance_status == "ok").all()
    assert everyone.period_hours[everyone.identity % 2 == 1].between(23, 25).all()
    drawn = frame[frame.identity.isin([2, 3])]
    _, few = all_cell_traces.trace_data(drawn, [metric], [2, 3], resolved(), "raw", "none", {}, population=frame)
    assert few.p_value.tolist() == everyone.p_value[everyone.identity.isin([2, 3])].tolist()
    single = {i: (c.hours.to_numpy(), c.corrected_expanded_integrated_density.to_numpy()) for i, c in frame.groupby("identity")}
    direct = workbench.drift_tests(single, resolved()["params"])
    assert everyone.p_value.tolist() == [row["p_value"] for row in direct.values()]
    assert sum("recorded_with_cell" in row["workbench_run_record_json"] for row in direct.values()) == 11


@needs_drift
def test_parallel_grid_gives_the_same_drift_results():
    frame, metric = population(cells=3), signal.DEFAULT_REPORTER_METRIC
    with workbench.analysis_session():
        serial, parallel = (all_cell_traces.trace_data(frame, [metric], [1, 2, 3], resolved(), "raw", "none", {},
                                                       workers=workers)[1] for workers in (1, 2))
    pd.testing.assert_series_equal(serial.p_value, parallel.p_value)
    assert serial.rhythm_status.tolist() == parallel.rhythm_status.tolist()


@needs_drift
def test_rhythms_module_reports_the_drift_test_as_the_overall_verdict():
    frame = population(cells=6)
    context = MeasurementContext(stem="t", labels=np.zeros((1, 2, 2), int), raw=np.zeros((1, 2, 2)),
                                 scale=Scale(30.0), identities=[], params={"rhythms": {
                                     "metrics": ["total"], "primary_rhythm_test": "drift", "rhythmic_alpha": .05,
                                     "null_surrogates_per_cell": 1, "workbench_config": {"drift_draws": 199}}})
    out = rhythms.derive(frame, context)
    table = out["rhythms"]
    assert set(table.primary_rhythm_test) == {"drift"} and set(table.metric) == {signal.DEFAULT_REPORTER_METRIC}
    planted = table[table.identity % 2 == 1]
    assert planted.rhythmic.all() and planted.best_period_hours.between(23, 25).all()
    methods = out["rhythm_methods"]
    assert set(methods.method) == {"lomb", "drift"} and set(methods.method[methods.primary.astype(bool)]) == {"drift"}
    assert out["rhythms_null"].surrogates.tolist() == [6]


def test_drift_is_refused_where_one_trace_is_tested_alone():
    with pytest.raises(ValueError, match="all cells of a recording together"):
        workbench.estimate_one([0, 1, 2], [1, 2, 3], resolved()["params"], "drift")


def test_only_figures_that_test_cells_together_offer_the_drift_test(tmp_path):
    from pymicroglia.figure_tables.actions import draw
    from pymicroglia.visualisation.figures import load

    offering = {key for key, spec in load().items() for option in spec.options if "drift" in (option.choices or ())}
    assert offering == {"all_cell_trace_grid"}
    with pytest.raises(ValueError, match="all cells of a recording together"):
        draw("metric_rhythm_matrix", tmp_path, significance_method="drift")


def test_missing_drift_test_names_the_workbench_version(monkeypatch):
    monkeypatch.setattr(workbench, "cw_rhythmicity_methods", lambda: ("jtk", "ejtk", "rain"))

    def refuse(*args, **kwargs):
        raise ValueError("unknown rhythmicity method 'drift'")

    monkeypatch.setattr(workbench.cw, "call", refuse)
    with pytest.raises(RuntimeError, match="no slow-drift test"):
        workbench.drift_tests({1: (np.arange(50.), np.arange(50.))}, {})
