"""Figure tables built by column equal the row-by-row route."""
import csv
import io

import numpy as np
import pandas as pd
import pytest

from pymicroglia.figure_tables import actions, radial_rhythms, tracking_tower
from pymicroglia.visualisation import bundle


def row_by_row(table):
    data = [list(values) for values in table.values()]
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow([str(name) for name in table])
    for row in range(max((len(column) for column in data), default=0)):
        writer.writerow([bundle._cell(column[row]) if row < len(column) else "nan" for column in data])
    return stream.getvalue().encode("utf-8")


def mixed():
    nan = np.nan
    return pd.DataFrame(dict(
        text=["a", "1", "nan", "inf, or", 'say "x"', "1e3"], partly=["a", nan, None, 3, 2.5, True],
        numbers=[1.5, nan, np.inf, -np.inf, -0., 1e20], whole=[1, 2, 3, -4, 5, 6], small=np.arange(6, dtype=np.float32) / 7,
        flag=[True, False] * 3, gaps=[nan] * 6, boxed=pd.Series([np.int64(3), np.bool_(True), np.float32(.1), "b", nan, None], dtype=object),
        when=pd.date_range("2026-01-01", periods=6), kind=pd.Categorical(list("aabbab"))))


def test_table_text():
    frame = mixed()
    as_lists = frame.to_dict("list")
    assert row_by_row(as_lists) == bundle.table_bytes(as_lists)
    assert row_by_row(as_lists) == bundle.table_bytes(actions._plain_columns(frame))
    arrays = dict(a=np.arange(4), b=np.array([True, False]), c=np.array([1., np.nan]), d=(1, 2.5), e=[], f=[1., 2.])
    assert row_by_row(arrays) == bundle.table_bytes(arrays)
    assert row_by_row({}) == bundle.table_bytes({})


@pytest.mark.parametrize("everywhere", (True, False))
def test_rows_that_hold_arrays(everywhere):
    points = np.random.default_rng(0).random((3, 2))
    rows = [dict(kind="centroid", identity=1, source_frame_index=np.int64(4), hours=2., x_px=1.5, light=np.nan, mask_present=True),
            dict(kind="perimeter_sample", identity=1, source_frame_index=4, hours=np.float64(2), vertex=np.arange(3),
                 x_px=points[:, 0], y_px=points[:, 1]),
            dict(kind="outline", identity=2, source_frame_index=5, hours=3., component=0, vertex=np.arange(3),
                 x_px=points[:, 1], y_px=points[:, 0])]
    if not everywhere:
        rows.append(dict(kind="source_frame", source_frame_index=5, hours=3., image_width=9, reason="No edge"))
    single = []
    for row in rows:
        height = max(len(v) if isinstance(v, np.ndarray) else 1 for v in row.values())
        single += [{k: v[i] if isinstance(v, np.ndarray) else v for k, v in row.items()} for i in range(height)]
    pd.testing.assert_frame_equal(pd.DataFrame(single), tracking_tower._long_table(rows), check_exact=True)


def one_frame_at_a_time(sholl, support_threshold, length_per_pixel):
    ring_count = int(sholl["ring"].nunique())
    inner, outer = (sholl[name].to_numpy(float) / length_per_pixel for name in ("radius_inner", "radius_outer"))
    prepared = sholl.copy()
    support = np.minimum(prepared["annulus_px"].to_numpy(float) / np.maximum(np.pi * (outer ** 2 - inner ** 2), 1e-12), 1.)
    prepared["ring_usable"] = (support >= support_threshold) & prepared["occupancy"].notna()

    def reduce_frame(group):
        usable = group["ring_usable"].to_numpy(bool)
        complete = len(group) == ring_count and int(usable.sum()) == ring_count
        return pd.Series({"hours": float(group["hours"].iloc[0]), "valid_rings": int(usable.sum()), "total_rings": ring_count,
                          radial_rhythms.VALUE_COLUMN: float(group.loc[usable, "occupancy"].mean()) if complete else np.nan})
    return prepared.groupby(["identity", "frame_index"], sort=True, as_index=False).apply(
        reduce_frame, include_groups=False).reset_index(drop=True), ring_count


@pytest.mark.parametrize("rings", (1, 6, 23))
def test_radial_occupancy(rings):
    rng = np.random.default_rng(rings)
    rows = pd.DataFrame([dict(identity=cell, frame_index=frame, hours=frame / 2, ring=ring, radius_inner=ring * 2., radius_outer=ring * 2. + 2)
                         for cell in (3, 1, 8) for frame in range(20) for ring in range(rings)])
    full = np.pi * (rows.radius_outer ** 2 - rows.radius_inner ** 2)
    rows["annulus_px"] = full * np.where(rng.random(len(rows)) < .02, .3, 1.)
    rows["occupancy"] = np.where(rng.random(len(rows)) < .02, np.nan, rng.random(len(rows)))
    rows = rows[rng.random(len(rows)) > .01].sample(frac=1, random_state=1)
    before, count = one_frame_at_a_time(rows, .8, 1.)
    after, again = radial_rhythms._relative_occupancy_trace(rows, support_threshold=.8, length_per_pixel=1.)
    assert count == again
    pd.testing.assert_frame_equal(before, after, check_exact=True)
