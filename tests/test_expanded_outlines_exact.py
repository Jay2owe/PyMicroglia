"""Expanded outlines measured from each cell's own pixels equal the whole-image route."""
import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import distance_transform_edt

from pymicroglia.measure import expanded_outlines as current
from pymicroglia.measure.expanded_outlines import background_mask, expand_frame
from pymicroglia.measure.mask_io import clock, paired


def whole_image(raw, labels, *, identities=(), source_frame_offset=0,
            frame_interval_h=.5, margin_px=3., background_inner_px=4.,
            background_outer_px=12., min_background_px=25, background_statistic="mean", blocked=None):
    """Compare original total, expanded total and background-corrected total.

    Background is the mean of finite unclaimed pixels 4--12 pixels beyond
    the expanded outline, excluding every cell's expansion and blocked
    foreground. Too little background yields a missing corrected measurement;
    negative corrected totals are retained. No temporal or image filtering.
    """
    offset, cadence = clock(source_frame_offset, frame_interval_h)
    if background_statistic not in {"mean", "median"}:
        raise ValueError("background_statistic must be mean or median")
    if not (np.isfinite(background_inner_px) and np.isfinite(background_outer_px)
            and 0 <= background_inner_px < background_outer_px):
        raise ValueError("background radii require 0 <= inner < outer")
    if isinstance(min_background_px, bool) or int(min_background_px) != min_background_px or min_background_px < 1:
        raise ValueError("min_background_px must be a positive integer")
    # Validate margin even when all frames are empty.
    if not np.isfinite(margin_px) or margin_px < 0:
        raise ValueError("margin_px must be finite and nonnegative")
    raw, labels = paired(raw, labels, offset)
    available = set(int(i) for i in np.unique(labels) if i)
    chosen = tuple(dict.fromkeys(map(int, identities))) or tuple(sorted(available))
    if not chosen or set(chosen) - available:
        raise ValueError("identities must name existing saved cells")
    if blocked is not None:
        blocked = np.asarray(blocked, dtype=bool)
        if blocked.shape != labels.shape:
            raise ValueError("blocked stack must match labels")
    expanded = np.zeros_like(labels)
    rows = []
    for source_frame in range(len(raw)):
        index = source_frame - offset
        a = labels[index] if 0 <= index < len(labels) else np.zeros(labels.shape[1:], labels.dtype)
        obstacle = blocked[index] if blocked is not None and 0 <= index < len(labels) else None
        grown = expand_frame(a, margin_px, obstacle)
        if 0 <= index < len(labels):
            expanded[index] = grown
        pixels = np.asarray(raw[source_frame], dtype=float)
        for identity in chosen:
            own = a == identity
            mask = grown == identity
            row = dict(identity=identity, source_frame_index=source_frame,
                       frame_index=index, hours=source_frame * cadence,
                       mask_present=bool(own.any()), area_px=np.nan,
                       expanded_area_px=np.nan, integrated_density=np.nan,
                       expanded_integrated_density=np.nan,
                       background_median=np.nan, background_per_pixel=np.nan,
                       background_statistic=background_statistic, background_px=0,
                       corrected_expanded_integrated_density=np.nan,
                       clipped_expansion_px=0, nearest_other_px=np.nan,
                       edge_limited=False, status="missing_mask")
            if own.any():
                distance = distance_transform_edt(~own)
                desired = distance <= margin_px
                other = (a > 0) & ~own
                clearance = float(distance_transform_edt(~other)[own].min()) if other.any() else np.inf
                ring = background_mask(grown, identity, background_inner_px,
                                       background_outer_px, obstacle)
                finite_ring = ring & np.isfinite(pixels)
                n = int(finite_ring.sum())
                background = float(getattr(np, background_statistic)(pixels[finite_ring])) if n >= min_background_px else np.nan
                original_total = float(pixels[own].sum()) if np.isfinite(pixels[own]).all() else np.nan
                total = float(pixels[mask].sum()) if np.isfinite(pixels[mask]).all() else np.nan
                yy, xx = np.nonzero(own)
                edge = min(yy.min(), xx.min(), a.shape[0]-1-yy.max(), a.shape[1]-1-xx.max())
                row.update(area_px=int(own.sum()), expanded_area_px=int(mask.sum()),
                           integrated_density=original_total, expanded_integrated_density=total,
                           background_median=float(np.median(pixels[finite_ring])) if n >= min_background_px else np.nan,
                           background_per_pixel=background, background_statistic=background_statistic, background_px=n,
                           corrected_expanded_integrated_density=total-background*mask.sum(),
                           clipped_expansion_px=int((desired & ~mask).sum()),
                           nearest_other_px=clearance, edge_limited=bool(edge < margin_px),
                           status="invalid_signal" if not np.isfinite(total) else
                                  "insufficient_background" if not np.isfinite(background) else "ok")
            rows.append(row)
    return dict(table=pd.DataFrame(rows), expanded_labels=expanded,
                identities=chosen, source_frame_offset=offset, frame_interval_h=cadence,
                margin_px=float(margin_px), background_statistic=background_statistic, background_inner_px=float(background_inner_px),
                background_outer_px=float(background_outer_px), min_background_px=int(min_background_px))


def recording(seed, dtype=np.float32, frames=5, size=70, cells=7):
    rng = np.random.default_rng(seed)
    raw = rng.gamma(2, 90, (frames, size, size)).astype(dtype)
    labels = np.zeros((frames, size, size), np.uint16)
    for frame in range(frames):
        for cell in range(1, cells + 1):
            if rng.random() < .15:
                continue
            y, x = rng.integers(0, size, 2)
            grid_y, grid_x = np.mgrid[:size, :size]
            labels[frame][np.hypot(grid_y - y, grid_x - x) <= rng.uniform(1, 7)] = cell
    return raw, labels, rng


@pytest.mark.parametrize("seed", range(12))
def test_every_value_and_type_is_unchanged(seed):
    raw, labels, rng = recording(seed, [np.float32, np.uint16, np.float64][seed % 3])
    options = dict(margin_px=[3., 0., 1.5, 5.2][seed % 4], background_inner_px=[4., 0., 2.5][seed % 3],
                   background_statistic=["mean", "median"][seed % 2], min_background_px=[25, 200][seed % 2],
                   source_frame_offset=[0, 2, 0][seed % 3])
    if seed % 3 == 1:
        raw = np.concatenate([raw, raw[:3]])
    if raw.dtype.kind == "f":
        raw[1, 10:14, 10:30] = np.nan
    if seed % 2:
        options["blocked"] = rng.random(labels.shape) < .05
    if seed % 5 == 0:
        options["identities"] = [int(v) for v in np.unique(labels)[[3, 1]]]
    before, after = whole_image(raw, labels, **options), current.analyse(raw, labels, **options)
    pd.testing.assert_frame_equal(before["table"], after["table"], check_exact=True)
    assert before["table"].to_csv() == after["table"].to_csv()
    assert before["expanded_labels"].dtype == after["expanded_labels"].dtype
    assert np.array_equal(before["expanded_labels"], after["expanded_labels"])
    assert {k: v for k, v in before.items() if k not in ("table", "expanded_labels")} \
        == {k: v for k, v in after.items() if k not in ("table", "expanded_labels")}


def test_always_present_cells_keep_whole_number_areas():
    raw, labels, _ = recording(1)
    labels[:] = 0
    labels[:, 5:12, 5:12], labels[:, 40:50, 40:44] = 1, 2
    before, after = whole_image(raw, labels), current.analyse(raw, labels)
    pd.testing.assert_frame_equal(before["table"], after["table"], check_exact=True)


def test_the_number_of_distance_maps_does_not_grow_with_cells(monkeypatch):
    calls = []
    monkeypatch.setattr(current, "distance_transform_edt",
                        lambda *a, **k: calls.append(1) or distance_transform_edt(*a, **k))
    raw, labels, _ = recording(2)
    current.analyse(raw, labels)
    assert not calls
