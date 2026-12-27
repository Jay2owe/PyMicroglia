"""Readings every few hours, cells inside or outside an ROI, and one added trace per slice."""

import json
import re

import numpy as np
import pandas as pd
import pytest

from pymicroglia import roi, workbench
from pymicroglia.figure_tables import all_cell_traces, cell_roi, whole_slice
from pymicroglia.measure import signal
from pymicroglia.measure.modules import rhythms

METRIC = signal.DEFAULT_REPORTER_METRIC
SINGLE = signal.frame_column(METRIC, [METRIC.removesuffix("_mean3")])


def cells(frames=480):
    """Cells 1 and 2 cycle together at 24 h, cell 2 with a gap; cell 3 is noise tracked for two days."""
    rng, hours, parts = np.random.default_rng(3), np.arange(frames) * .5, []
    for identity, size, x in ((1, 300, 10), (2, 30, 12), (3, 0, 40)):
        light = 1000. * identity + rng.normal(0, 4, frames) + size * np.cos(2 * np.pi * hours / 24)
        if identity == 2:
            light[100:130] = np.nan
        if identity == 3:
            light[96:] = np.nan
        parts.append(pd.DataFrame({
            "identity": identity, "frame_index": np.arange(frames), "hours": hours, SINGLE: light,
            METRIC: pd.Series(light).rolling(3, center=True).mean(), "centroid_x": float(x), "centroid_y": 10.}))
    frame = pd.concat(parts, ignore_index=True)
    frame.loc[frame.identity.eq(2) & (frame.frame_index % 5 < 2), "centroid_x"] = 40.  # outside in 40% of frames
    return frame.dropna(subset=[SINGLE]).reset_index(drop=True)


def native(frame):
    clock = frame[["frame_index", "hours"]].drop_duplicates().sort_values("frame_index")
    return pd.concat([clock.merge(cell.drop(columns="hours"), on="frame_index", how="left").assign(identity=identity)
                      for identity, cell in frame.groupby("identity")], ignore_index=True)


def resolved(**chosen):
    return workbench.resolve_analysis_options(rhythms.DEFAULTS, {
        **workbench.CIRCADIAN_ANALYSIS_OPTION_DEFAULTS, "detrend": "asls", "multiple_testing": "none", **chosen}.get)


def run(sampling, ids=(1, 2, 3), view="detrended", chosen=None, **more):
    return all_cell_traces.trace_data(native(cells()), [METRIC], list(ids), resolved(**(chosen or {})), view, "none", {},
                                      sampling=workbench.sampling_settings(sampling), **more)


def outline(folder, name="area.roi"):
    return roi.write_roi(folder / name, roi.Polygon("area", np.array([0, 30, 30, 0]), np.array([0, 0, 30, 30])))


@pytest.fixture
def saved(tmp_path):
    folder = tmp_path / "run" / "measure" / "movie"
    folder.mkdir(parents=True)
    cells().to_csv(folder / "cell_frame.csv", index=False)
    (tmp_path / "run" / "manifest.json").write_text(json.dumps({"movies": [{"stem": "movie", "modules": []}]}))
    return tmp_path


def read(folder, name):
    return pd.read_csv(next(folder.rglob("*" + name)))


def words(folder):
    """The figure's text, with wrapped lines joined."""
    drawn = next(folder.rglob("*.svg")).read_text(encoding="utf8")
    return " ".join(" ".join(re.findall(r"<text[^>]*>([^<]*)", drawn)).split())


@pytest.mark.parametrize("value", ["two hours", "2 days", 2, {}, {"every": 2}, {"every_hours": 2, "min_present": 2},
                                   {"every_hours": 2, "first": "2026-01-01"}])
def test_an_unclear_spacing_is_refused(value):
    with pytest.raises(ValueError):
        workbench.sampling_settings(value)
    assert workbench.sampling_settings(None) is None


def test_averages_use_single_frames_and_need_half_of_them():
    points, tests = run("2 h", view="raw")
    first = points[points.identity.eq(1)]
    light = cells().query("identity == 1")[SINGLE].to_numpy()
    np.testing.assert_allclose(first.filtered_value, light.reshape(-1, 4).mean(axis=1))
    np.testing.assert_allclose(first.hours, np.arange(120) * 2 + .75)
    gap = points[points.identity.eq(2) & points.filtered_value.isna()]
    assert gap.hours.tolist() == [50.75, 52.75, 54.75, 56.75, 58.75, 60.75, 62.75]
    assert tests.period_hours[:2].tolist() == pytest.approx([24, 24], abs=.3)
    assert json.loads(tests.timepoints_json[0])["every_hours"] == 2


def test_a_single_reading_is_a_measured_value():
    points, _ = run({"every_hours": 4, "method": "nearest"}, ids=(1,), view="raw", chosen={"period_min_hours": 16.})
    frame = native(cells()).query("identity == 1").set_index("hours")[METRIC]
    seen = points.dropna(subset=["filtered_value"])
    assert set(np.diff(points.hours)) == {4.}
    np.testing.assert_array_equal(seen.filtered_value, frame.loc[seen.hours])


def test_the_baseline_is_as_stiff_per_hour_and_gaps_stay_blank():
    fine, _ = run(None, ids=(1,))
    coarse, _ = run("2 h", ids=(1, 2))
    every = fine.processed_value.to_numpy()[:480].reshape(-1, 4)[1:-1].mean(axis=1)
    one = coarse[coarse.identity.eq(1)].processed_value.to_numpy()[1:-1]
    assert np.abs((one - one.mean()) - (every - every.mean())).max() < 15
    two = coarse[coarse.identity.eq(2)]
    assert two.processed_value.isna().tolist() == two.filtered_value.isna().tolist()


def test_what_cannot_be_seen_is_refused():
    with pytest.raises(ValueError, match="cannot show periods under 8 h"):
        run("4 h", chosen={"period_min_hours": 6.})
    with pytest.raises(ValueError, match="reads every frame"):
        run("2 h", chosen={"significance_method": workbench.DRIFT_TEST})


def test_sampling_works_with_the_best_stretch_and_with_workers():
    stretch = workbench.stretch_settings("5 days")
    with workbench.analysis_session():
        one, two = (run("2 h", ids=(1, 2), stretch=stretch, workers=workers) for workers in (1, 2))
    pd.testing.assert_frame_equal(one[0], two[0])
    assert one[0].groupby("identity").size().tolist() == [60, 60]
    assert one[1].period_hours.tolist() == pytest.approx([24, 24], abs=.5)


def test_leaving_the_options_out_changes_nothing():
    from pymicroglia.visualisation.figures import load
    defaults = {one.name: one.default for one in load()["all_cell_trace_grid"].options}
    assert defaults["timepoints"] is None and defaults["cell_roi"] is None
    points, tests = run(None, ids=(1,))
    assert "timepoints_json" not in tests and "roi_share" not in tests and len(points) == 480


@pytest.mark.parametrize("kind", ["roi", "zip", "tif"])
def test_a_cell_is_inside_by_its_share_of_tracked_frames(tmp_path, kind):
    path = outline(tmp_path)
    if kind == "zip":
        path = tmp_path / "set.zip"
        roi.write_roi_zip(path, [roi.read_roi(tmp_path / "area.roi")])
    if kind == "tif":
        import tifffile
        path = tmp_path / "area.tif"
        tifffile.imwrite(path, roi.read_roi(tmp_path / "area.roi").to_mask((60, 60)).astype("uint8"))
    frame = cells()
    settle = lambda **more: cell_roi.cells_in_roi(frame, [1, 2, 3], cell_roi.roi_settings({"file": path, **more}))
    kept, share = settle()
    assert kept == [1, 2] and share[1] == 1 and share[2] == pytest.approx(.6, abs=.01) and share[3] == 0
    assert settle(min_share=.7)[0] == [1]
    assert settle(keep="outside")[0] == [3] and settle(keep="outside", min_share=.7)[0] == [2, 3]


def test_a_wrong_outline_is_refused(tmp_path):
    import tifffile
    frame = cells()
    tifffile.imwrite(tmp_path / "small.tif", np.ones((20, 20), "uint8"))
    choose = lambda value, ids=(1, 2, 3): cell_roi.cells_in_roi(frame, list(ids), cell_roi.roi_settings(value))
    with pytest.raises(ValueError, match="beyond"):
        choose(tmp_path / "small.tif")
    with pytest.raises(ValueError, match="No measured cell is outside the ROI"):
        choose({"file": outline(tmp_path), "keep": "outside"}, ids=(1,))
    with pytest.raises(FileNotFoundError):
        choose(tmp_path / "missing.roi")
    for value in ({}, {"file": "x.roi", "keep": "near"}, {"file": "x.roi", "min_share": 0}, {"file": "x.roi", "side": 1}):
        with pytest.raises(ValueError):
            cell_roi.roi_settings(value)


def test_the_grid_says_what_it_drew(saved):
    from pymicroglia.figure_tables.actions import draw
    draw("all_cell_trace_grid", saved / "run", stem="movie", timepoints="2 h", cell_roi=str(outline(saved)),
         detrend="asls", output_dir=saved / "out", output_formats=["svg"])
    tests = read(saved / "out", "statistics.csv")
    assert tests.identity.tolist() == [1, 2] and tests.roi_share[0] == 1
    assert "2 h averages" in words(saved / "out") and "inside the ROI" in words(saved / "out")
    assert "3-frame mean" not in words(saved / "out")


def by_hand(frame, ids):
    total = 0
    for identity in ids:
        light = frame[frame.identity.eq(identity)].set_index("frame_index")[SINGLE].reindex(range(480)).to_numpy()
        blocks = light.reshape(-1, 4)
        mean = np.where(np.isfinite(blocks).sum(axis=1) >= 2, np.nanmean(np.where(np.isfinite(blocks).any(axis=1)[:, None], blocks, 0), axis=1), np.nan)
        seen = np.isfinite(mean)
        params = {**resolved()["params"], "detrend_asls_smoothness": 1e6 / 256}
        flat = np.interp(np.arange(120), np.flatnonzero(seen), mean[seen])
        level = np.asarray(workbench.detrend_trace(np.arange(120) * 2 + .75, flat, params)["values"], float)
        level[~seen] = np.nan
        total = total + np.nan_to_num((level - np.nanmean(level)) / np.nanstd(level, ddof=1))
    return total


def test_the_whole_slice_adds_cells_and_never_divides(saved):
    from pymicroglia.figure_tables.actions import draw
    draw("whole_slice_trace", saved / "run", stem="movie", output_dir=saved / "out", output_formats=["svg"])
    table, listed = read(saved / "out", "whole_slice.csv"), read(saved / "out", "movie_cells.csv").set_index("identity")
    scaled, total = (table[table.trace.eq(name)].reset_index(drop=True) for name in ("scaled", "total"))
    np.testing.assert_allclose(scaled.value, by_hand(cells(), (1, 2)), atol=1e-9)
    assert set(scaled.cells) == {1, 2}
    light = cells().pivot(index="frame_index", columns="identity", values=SINGLE).sum(axis=1).to_numpy()
    np.testing.assert_allclose(total.light, light.reshape(-1, 4).mean(axis=1))
    assert listed.in_scaled.tolist() == [True, True, False] and "48 h, under 72 h" in listed.reason[3]


def test_the_whole_slice_at_every_frame_and_by_roi(saved):
    from pymicroglia.figure_tables.actions import draw
    draw("whole_slice_trace", saved / "run", stem="movie", timepoints=None, output_dir=saved / "out", output_formats=["svg"],
         cell_roi={"file": str(outline(saved)), "keep": "outside", "name": "drawn area"}, min_tracked_hours=24)
    table = read(saved / "out", "whole_slice.csv")
    assert table.groupby("trace").size().tolist() == [480, 480] and table.cells.max() == 1
    assert "outside the drawn area" in words(saved / "out") and "Whole-slice" not in words(saved / "out")


@pytest.mark.parametrize('rounding', [0, 1e-7])
def test_a_cell_whose_light_never_changes_is_left_out(rounding, monkeypatch):
    remove = whole_slice.workbench.remove_baseline
    noise = rounding * np.sin(np.arange(480) * 1.7)
    monkeypatch.setattr(whole_slice.workbench, 'remove_baseline', lambda *args: remove(*args) + noise[:len(args[0])])
    light = pd.DataFrame([np.full(480, 5.), 100 + np.cos(np.arange(480) / 7)], index=[1, 2])
    traces, _, listed = whole_slice.added_traces(light, np.arange(480) * .5, params=resolved()["params"])
    assert listed.reason.tolist() == ["light never changes", ""] and traces[traces.trace.eq("scaled")].cells.max() == 1
