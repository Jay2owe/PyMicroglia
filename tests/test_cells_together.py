"""Whole-movie versions of per-cell display helpers equal asking for one cell at a time."""
import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage as ndi

from pymicroglia._outlines import outer_boundaries
from pymicroglia.measure import cell_signal, expanded_channels, mask_geometry
from pymicroglia.measure.expanded_outlines import analyse
from pymicroglia.measure.pieces import Pieces
from pymicroglia.measure.signal import (bigger_outline_light, bigger_outline_lights, cell_background,
                                        cell_backgrounds)
from pymicroglia.visualisation import cell_scale_bar, cell_tiles


def recording(seed, dtype=np.float32, frames=5, size=80, cells=9):
    rng = np.random.default_rng(seed)
    raw = rng.gamma(2, 90, (frames, size, size)).astype(dtype)
    labels = np.zeros((frames, size, size), np.uint16)
    grid = np.indices((size, size))
    for frame in range(frames):
        for cell in range(1, cells + 1):
            if rng.random() < .15:
                continue
            centre = rng.integers(0, size, 2)
            labels[frame][np.hypot(*(grid - centre[:, None, None])) <= rng.uniform(1, 9)] = cell * 3
    return raw, labels


@pytest.mark.parametrize("seed", range(9))
def test_light_and_background_of_every_cell(seed):
    raw, labels = recording(seed, [np.float32, np.uint16, np.float64][seed % 3])
    if seed == 0:
        labels[0][labels[0] == 0] = 40                     # no empty pixel is left anywhere
    if seed == 6:
        raw[1, 20:30] = np.nan
    cells = Pieces(labels)
    pairs = list(zip(cells.frame.tolist(), cells.label.tolist()))
    windows = [ndi.find_objects(labels[f])[c - 1] for f, c in pairs]
    one = np.array([bigger_outline_light(labels[f], raw[f], c, w) for (f, c), w in zip(pairs, windows)])
    assert np.array_equal(one, np.column_stack(bigger_outline_lights(labels, raw, cells)), equal_nan=True)
    ring = [cell_background(labels[f], raw[f], c) for f, c in pairs]
    assert np.array_equal(ring, cell_backgrounds(labels, raw, cells), equal_nan=True)
    total = [np.sum(raw[f][labels[f] == c], dtype=np.float64) for f, c in pairs]
    assert np.array_equal(total, cells.native_totals(raw), equal_nan=True)


def test_large_cells_add_in_the_same_order():
    raw = np.random.default_rng(3).gamma(2, 90, (2, 260, 260)).astype(np.float32)
    labels = np.ones(raw.shape, np.uint8)
    labels[:, 200:] = 2
    expected = [np.sum(raw[f][labels[f] == c], dtype=np.float64) for f in range(2) for c in (1, 2)]
    assert np.array_equal(Pieces(labels).native_totals(raw), expected)


def drawn_one_by_one(labels, width):
    out = np.zeros_like(labels)
    for index, frame in enumerate(labels):
        for identity in np.unique(frame[frame > 0]):
            mask = frame == identity
            out[index][ndi.binary_dilation(mask, iterations=width) & ~mask] = identity
    return out


@pytest.mark.parametrize("width", (1, 2, 5))
@pytest.mark.parametrize("dtype", (np.uint16, np.int32, np.uint8))
def test_outside_boundaries(width, dtype):
    for seed in range(4):
        labels = recording(seed)[1].astype(dtype)
        if dtype is np.int32:
            labels[0, :5, :5] = -4
        drawn = outer_boundaries(labels, width)
        assert drawn.dtype == dtype and np.array_equal(drawn, drawn_one_by_one(labels, width))
        assert np.array_equal(outer_boundaries(labels[0], width), drawn[0])
    thin = np.array([[0, 1, 0, 2, 2, 0]], dtype)
    assert np.array_equal(outer_boundaries(thin, 40), drawn_one_by_one(thin[None], 40)[0])


@pytest.mark.parametrize("seed", range(4))
def test_channel_comparison_equals_one_cell_at_a_time(tmp_path, seed, monkeypatch):
    raw, labels = recording(seed)
    offset = seed % 2
    raw = np.concatenate([raw[:offset], raw])
    blocked = np.random.default_rng(seed).random(labels.shape) < .03
    for name, data in (("labels", labels), ("raw", raw), ("green", raw * 3), ("blocked", blocked.astype(np.uint8))):
        tifffile.imwrite(tmp_path / f"{name}.tif", data, photometric="minisblack")
    options = [None, dict(margin_px=2., background_statistic="median")][seed // 2]
    monkeypatch.setattr(expanded_channels, "frames_at_once", lambda shape: 2)
    expanded_channels.measure({"raw": tmp_path / "raw.tif", "green": tmp_path / "green.tif"}, tmp_path / "labels.tif",
                              output_dir=tmp_path / "out", source_frame_offset=offset, options=options,
                              blocked=tmp_path / "blocked.tif")
    rows, chosen = [], [int(v) for v in np.unique(labels) if v]
    for source in range(len(raw)):
        index = source - offset
        frame = labels[index] if index >= 0 else np.zeros_like(labels[0])
        for identity in chosen:
            for name, scale in (("raw", 1), ("green", 3)):
                if (frame == identity).any():
                    row = expanded_channels.analyse_frame(raw[source] * scale, frame, identity,
                                                          blocked=blocked[index], options=options)[0]
                else:
                    row = dict(mask_present=False, status="missing_mask", area_px=np.nan, expanded_area_px=np.nan,
                               integrated_density=np.nan, expanded_integrated_density=np.nan,
                               corrected_expanded_integrated_density=np.nan)
                row.update(identity=identity, channel=name, source_frame_index=source, frame_index=index,
                           hours=source * .5)
                rows.append(row)
    pd.DataFrame(rows).to_csv(tmp_path / "expected.csv", index=False)
    assert (tmp_path / "expected.csv").read_bytes() == (tmp_path / "out/cell_frame.csv").read_bytes()
    grown = analyse(raw, labels, source_frame_offset=offset, blocked=blocked, **(options or {}))["expanded_labels"]
    assert np.array_equal(tifffile.imread(tmp_path / "out/expanded_labels.tif"), grown)


def test_cell_signal_does_not_depend_on_how_many_frames_are_held(monkeypatch):
    raw, labels = recording(5, np.uint16)
    whole = cell_signal.analyse(raw, labels, background=True)
    monkeypatch.setattr(cell_signal, "frames_at_once", lambda shape: 1)
    pd.testing.assert_frame_equal(whole, cell_signal.analyse(raw, labels, background=True), check_exact=True)


def rows_line_by_line(mask: np.ndarray, *, left: int = 0, top: int = 0) -> list[int]:
    """Flatten occupied runs as y, inclusive x start, exclusive x end."""
    rows: list[int] = []
    for y, line in enumerate(mask):
        edges = np.flatnonzero(np.diff(np.pad(line.astype(np.int8), (1, 1))))
        for x0, x1 in edges.reshape(-1, 2):
            rows.extend((int(y + top), int(x0 + left), int(x1 + left)))
    return rows


def _corners(points: np.ndarray) -> np.ndarray:
    """Remove only exactly collinear vertices, preserving the outline."""
    if len(points) < 4:
        return points
    closed = np.array_equal(points[0], points[-1])
    body = points[:-1] if closed else points
    before = body - np.roll(body, 1, axis=0)
    after = np.roll(body, -1, axis=0) - body
    keep = (before[:, 0] * after[:, 1] != before[:, 1] * after[:, 0])
    keep |= np.sum(before * after, axis=1) < 0
    if not closed:
        keep[0] = keep[-1] = True
    result = body[keep]
    return np.vstack((result, result[:1])) if closed else result


def outline_one_by_one(yy: np.ndarray, xx: np.ndarray) -> dict:
    """Encode all pixels of one saved identity in one observed frame."""
    from skimage.measure import find_contours

    left, top = int(xx.min()), int(yy.min())
    right, bottom = int(xx.max()) + 1, int(yy.max()) + 1
    crop = np.zeros((bottom - top, right - left), bool)
    crop[yy - top, xx - left] = True
    centre = [float(xx.mean()) + .5, float(yy.mean()) + .5]
    # Record integer rounding once; Python and JavaScript have different ties.
    anchor = [int(np.floor(xx.mean() + .5)), int(np.floor(yy.mean() + .5))]
    contours = []
    for path in find_contours(np.pad(crop, 1), .5, fully_connected="high"):
        xy = np.column_stack((path[:, 1] + left - .5, path[:, 0] + top - .5))
        contours.append(_corners(xy).tolist())
    return {"centre": centre, "anchor": anchor, "bounds": [left, top, right, bottom],
            "runs": rows_line_by_line(crop, left=left, top=top), "contours": contours}


@pytest.mark.parametrize("seed", range(8))
def test_outlines_runs_and_bounds_are_the_same_text(seed):
    labels = recording(seed)[1]
    rng = np.random.default_rng(seed)
    labels[rng.random(labels.shape) < [.02, .3, .5, 0][seed % 4]] = 0        # holes, specks and corner contacts
    if seed == 7:
        labels[1] = 0
    cells = Pieces(labels)
    expected = [outline_one_by_one(*np.nonzero(labels[f] == c)) for f, c in zip(cells.frame, cells.label)]
    assert json.dumps(expected) == json.dumps(mask_geometry.observations(cells))
    again = [mask_geometry.observation(*np.nonzero(labels[f] == c)) for f, c in zip(cells.frame, cells.label)]
    assert json.dumps(expected) == json.dumps(again)
    assert mask_geometry.observations(Pieces(labels[:0])) == []


def test_scale_bars_match_painting_each_picture():
    rng = np.random.default_rng(0)
    for height, width in ((20, 30), (25, 35), (30, 41), (60, 90), (128, 128), (200, 77)):
        for source in (1, 7, 31, 64, 500, 12345):
            rgb = rng.integers(0, 256, (height, width, 3), np.uint8)
            assert np.array_equal(cell_scale_bar._draw_source_pixel_bar(rgb, source),
                                  cell_scale_bar._paint_source_pixel_bar(rgb, source))
