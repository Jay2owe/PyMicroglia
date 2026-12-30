"""Long-form radial occupancy and classical Sholl intersections.

The profile is built twice, under two ring widths, because the two answer
different questions and neither answers the other's:

``cell``    the rings divide the cell's **own** 95% reach, so every cell gets
            ``n_rings`` rings that all land inside it. Ring 3 is "half way out"
            for every cell, whatever its size, which is what makes shapes
            comparable between a small cell and a large one. Ring 3 is *not* the
            same distance for two cells, so this scaling cannot answer "how far
            out, in pixels".
``global``  one width for the whole movie, so ring 3 is the same distance for
            every cell and profiles can be pooled on an absolute axis. A small
            cell then occupies only the first ring or two, and its outer rings
            are empty rather than missing.

Both are written to ``sholl.csv``, distinguished by the ``scaling`` column, and
every summary column appears twice with a ``_scale_cell`` / ``_scale_global``
suffix. The alternative - picking one - was tried and is what produced the
defect below.

**Why the global width is a percentile and not the maximum.** It used to be the
largest reach anywhere in the movie divided by ``n_rings``. On the reference
dataset one two-piece object - a tracking artefact whose halves sat 120 px apart
- pushed that maximum to 124 px and so set a 20.7 px ring against a typical cell
reach of 8.4 px mean, 7.5 px median. 96% of cell-frames then occupied exactly
one ring and 58.5% had no skeleton crossing at any radius: a profile with no
shape, from which no summary can be computed. ``global_reach_percentile``
defaults to 99 so that one outlier cannot set the scale for everyone.

Ported from Motion's ``analysis/modules/sholl.py`` on 2026-09-21 (stage 04 of the Motion port); the arithmetic is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from pymicroglia.measure.context import MeasurementContext
from pymicroglia.measure.declare import Column, Output, measurement
from pymicroglia.measure.pieces import (Pieces, blocks, exact_limit, frames_read_together, in_threads, linked_components,
                                         pieces_of)

#: Bumped when this module's arithmetic changes; recorded in the run record.
METHOD_VERSION = "2026-09-21-sholl-v1"


DEFAULTS = {
    "n_rings": 6,
    "ring_width": None,
    "global_reach_percentile": 99.0,
    "centre": "soma",
    "exclude_other_identities": True,
}

#: The two ring widths every cell-frame is measured under, and the suffix each
#: one's summary columns carry. Written out as data rather than branched on in
#: three places, so adding a third scaling stays a one-line change.
SCALINGS = ("cell", "global")
#: Pixels whose rings are worked out in one go.
PIXELS_TOGETHER = 250_000
SUFFIX = {"cell": "_scale_cell", "global": "_scale_global"}


def _centre(mask: np.ndarray, raw: np.ndarray | None, mode: str) -> tuple[float, float]:
    centroid = ndi.center_of_mass(mask)
    if mode in {"centroid", "centre", "center"} or raw is None:
        return float(centroid[0]), float(centroid[1])
    weights = np.asarray(raw, dtype=float).copy()
    values = weights[mask]
    if not values.size:
        return float(centroid[0]), float(centroid[1])
    weights = np.where(mask, np.maximum(weights - float(np.nanmin(values)), 0.0), 0.0)
    if not np.isfinite(weights).all() or float(weights.sum()) <= 0:
        return float(centroid[0]), float(centroid[1])
    centre = ndi.center_of_mass(weights)
    return float(centre[0]), float(centre[1])


def _centres(pieces: Pieces, raw: np.ndarray | None, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """:func:`_centre` of every piece, in image rows and columns."""
    if mode in {"centroid", "centre", "center"} or raw is None:
        return pieces.centre_y, pieces.centre_x
    centre_y, centre_x = pieces.centre_y.copy(), pieces.centre_x.copy()
    values = pieces.values(raw)
    start, count = pieces.start, pieces.count
    weights = np.maximum(values - np.repeat(np.fmin.reduceat(values, start), count), 0.0)
    limit = exact_limit(values, start)
    total = np.add.reduceat(weights, start)
    along_y = np.add.reduceat(weights * pieces.y, start)
    along_x = np.add.reduceat(weights * pieces.x, start)
    exact = np.maximum(total, np.maximum(along_y, along_x)) < limit
    usable = exact & (total > 0)
    centre_y[usable] = along_y[usable] / total[usable]
    centre_x[usable] = along_x[usable] / total[usable]
    # A sum that could round depends on the order it was added in, so those
    # few are worked out over the whole image, as they always were.
    for index in np.flatnonzero(~exact):
        image = np.asarray(pieces.labels[pieces.frame[index]]) == pieces.label[index]
        centre_y[index], centre_x[index] = _centre(image, raw[pieces.frame[index]], mode)
    return centre_y, centre_x


def _ring_of(distance: np.ndarray, width: np.ndarray, n_rings: int) -> np.ndarray:
    """Which ring each distance falls in; ``n_rings`` for beyond the last one."""
    ring = np.minimum(distance / width, n_rings).astype(np.int64)
    # The division can land one ring out right on an edge; the edges decide.
    ring += (ring < n_rings) & (distance >= (ring + 1) * width)
    ring -= distance < ring * width
    return ring


def _runs(count):
    """Neighbouring pieces taken together, as slices of the pieces and of their pixels."""
    ends = np.cumsum(count)
    first, total = 0, 0
    while first < len(ends):
        last = max(first + 1, int(np.searchsorted(ends, total + PIXELS_TOGETHER, side="right")))
        yield slice(first, last), slice(total, int(ends[last - 1]))
        first, total = last, int(ends[last - 1])


def _distances(pieces: Pieces, centre_y, centre_x) -> np.ndarray:
    """How far every pixel is from the centre of its own piece."""
    out = np.empty(len(pieces.y))
    for some, pixels in _runs(pieces.count):
        count = pieces.count[some]
        np.hypot(pieces.y[pixels] - np.repeat(centre_y[some], count),
                 pieces.x[pixels] - np.repeat(centre_x[some], count), out=out[pixels])
    return out


def _occupied(distances, count, width_px, n_rings: int) -> np.ndarray:
    """How many of its own pixels each piece has in each ring."""
    out = np.empty((len(count), n_rings), dtype=np.int64)
    for some, pixels in _runs(count):
        size = some.stop - some.start
        owner = np.repeat(np.arange(size), count[some])
        ring = _ring_of(distances[pixels], width_px[some][owner], n_rings)
        inside = ring < n_rings
        out[some] = np.bincount(owner[inside] * n_rings + ring[inside],
                                minlength=size * n_rings).reshape(-1, n_rings)
    return out


def _ring_areas(labels, pieces: Pieces, centre_y, centre_x, widths, n_rings: int, exclude_others: bool):
    """How many image pixels each ring of each piece holds, one table per ring width.

    With ``exclude_others`` a pixel of another cell is not part of the ring.
    """
    reach = np.ceil(np.max([w for w in widths], axis=0) * n_rings).astype(np.int64) + 1
    longest = int(np.hypot(*pieces.shape)) + 2
    reach = np.minimum(reach, longest)
    rows, cols = pieces.shape
    out = [np.zeros((pieces.size, n_rings), dtype=np.int64) for _ in widths]

    def work(chosen, held, first):
        span = np.arange(-int(reach[chosen].max()), int(reach[chosen].max()) + 2)
        y = np.floor(centre_y[chosen]).astype(np.int64)[:, None] + span
        x = np.floor(centre_x[chosen]).astype(np.int64)[:, None] + span
        dy, dx = y - centre_y[chosen][:, None], x - centre_x[chosen][:, None]
        distance = np.sqrt((dy * dy)[:, :, None] + (dx * dx)[:, None, :])
        free = np.zeros(distance.shape, dtype=bool)
        for k, index in enumerate(chosen):
            top, left = y[k, 0], x[k, 0]
            a, b = max(top, 0), min(top + len(span), rows)
            c, d = max(left, 0), min(left + len(span), cols)
            if exclude_others:
                here = held[pieces.frame[index] - first, a:b, c:d]
                free[k, a - top:b - top, c - left:d - left] = (here == 0) | (here == pieces.label[index])
            else:
                free[k, a - top:b - top, c - left:d - left] = True
        base = (np.arange(len(chosen)) * (n_rings + 1))[:, None, None]
        for width, counts in zip(widths, out):
            each = width[chosen][:, None, None]
            along = np.minimum(distance / each, n_rings + 0.5)
            ring = along.astype(np.int64)
            # A square root of a sum of squares and ``hypot`` can differ in the
            # last bit. That only matters on a ring edge, so look there again.
            k, i, j = np.nonzero(np.abs(along - np.rint(along)) < 1e-9)
            ring[k, i, j] = _ring_of(np.hypot(dy[k, i], dx[k, j]), width[chosen][k], n_rings)
            ring += base
            counts[chosen] = np.bincount(ring[free], minlength=len(chosen) * (n_rings + 1)) \
                .reshape(len(chosen), n_rings + 1)[:, :n_rings]

    # Squares of similar size are worked out together, from a short run of frames.
    step = frames_read_together(pieces.shape)
    for first in range(0, len(labels), step):
        start, stop = np.searchsorted(pieces.frame, (first, first + step))
        order = start + np.argsort(reach[start:stop], kind="stable")
        side = 2 * reach[order] + 2
        held = np.asarray(labels[first:first + step]) if exclude_others else None
        in_threads(lambda part: work(order[part], held, first), blocks(side * side, 250_000))
    return out


def _crossings(skeleton, distance: np.ndarray, edges: np.ndarray, size: int) -> np.ndarray:
    """How many separate skeleton stretches cross the middle of each ring."""
    mid = (edges[:, :-1] + edges[:, 1:]) / 2.0
    n_rings = mid.shape[1]
    member = np.abs(distance[:, None] - mid[skeleton.piece]) <= 0.75
    number = np.cumsum(member.reshape(-1)).reshape(member.shape) - 1
    link, ring = np.nonzero(member[skeleton.a] & member[skeleton.b])
    count = int(member.sum())
    group = linked_components(count, number[skeleton.a[link], ring], number[skeleton.b[link], ring])
    pixel, ring = np.nonzero(member)
    _, first = np.unique(group, return_index=True)
    return np.bincount(skeleton.piece[pixel[first]] * n_rings + ring[first],
                       minlength=size * n_rings).reshape(size, n_rings)


def _decay(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """``np.polyfit(x, y, 1)`` for many short lists of one length.

    The same steps in the same order: scale the columns, then the library's
    least-squares routine once per list.
    """
    lhs = np.stack([x, np.ones_like(x)], axis=2)
    scale = np.sqrt((lhs * lhs).sum(axis=1))
    lhs = lhs / scale[:, None, :]
    rcond = x.shape[1] * np.finfo(x.dtype).eps
    try:
        from numpy.linalg import _umath_linalg
        solution = _umath_linalg.lstsq(lhs, y[:, :, None], rcond)[0][:, :, 0]
    except (ImportError, AttributeError, TypeError, ValueError):
        solution = np.array([np.linalg.lstsq(a, b, rcond)[0] for a, b in zip(lhs, y)])
    return solution / scale


def _summarise_profiles(intersections: np.ndarray, occupied: np.ndarray, annulus: np.ndarray,
                        width_px: np.ndarray) -> dict[str, np.ndarray]:
    """Reduce every cell-frame's rings to the classical Sholl readouts.

    One row per cell-frame, one column per ring, always all the rings: an
    unoccupied ring is a zero, not a missing value. Every integral below
    therefore runs over the whole profile as defined, not over the part the
    cell happens to fill, and the two are different numbers whenever a cell is
    smaller than the profile.
    """
    cells, n = intersections.shape
    here = np.arange(cells)
    intersections, occupied, annulus = (np.ascontiguousarray(v, dtype=float)
                                        for v in (intersections, occupied, annulus))
    with np.errstate(divide="ignore", invalid="ignore"):
        occupancy = np.where(annulus > 0, occupied / annulus, np.nan)
        mid = (np.arange(n) + 0.5) * width_px[:, None]
        outer = (np.arange(n) + 1.0) * width_px[:, None]
        peak = intersections.max(axis=1)
        inner_crossings = intersections[:, 0]
        filled = occupied > 0
        any_filled = filled.any(axis=1)
        last = n - 1 - np.argmax(filled[:, ::-1], axis=1)

        # The decay slope, log(crossings / ring area) against radius. Fitted only
        # where there is something to fit; ``points`` is reported so a reader can
        # see a two-point "regression" for what it is.
        usable = (intersections > 0) & (annulus > 0)
        points = usable.sum(axis=1)
        slope, r_squared = np.full(cells, np.nan), np.full(cells, np.nan)
        for size in np.unique(points[points >= 2]):
            rows = np.flatnonzero(points == size)
            ring = np.nonzero(usable[rows])[1].reshape(len(rows), size)
            pick = (rows[:, None], ring)
            y = np.log10(intersections[pick] / annulus[pick])
            x = mid[pick]
            fit = _decay(x, y)
            slope[rows] = fit[:, 0]
            predicted = (np.zeros_like(x) * x + fit[:, :1]) * x + fit[:, 1:]
            total = ((y - y.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
            r_squared[rows] = np.where(total > 0, 1.0 - ((y - predicted) ** 2).sum(axis=1) / total, np.nan)

        weight = occupied.sum(axis=1)
        # The value at which half the weight lies to either side, beside the
        # weighted mean because occupancy against radius is right-skewed: a few
        # pixels far out drag a mean that no ring actually sits at.
        crossing = (np.cumsum(occupied, axis=1) < (0.5 * weight)[:, None]).sum(axis=1)
        outer_occupancy = np.where(any_filled, occupancy[here, last], np.nan)
        return {
            "max_intersections": peak,
            "critical_radius": mid[here, np.argmax(intersections, axis=1)],
            "auc": intersections.sum(axis=1) * width_px,
            "ramification_index": np.where(inner_crossings != 0, peak / inner_crossings, np.nan),
            "regression_coefficient": slope,
            "regression_r2": r_squared,
            "regression_points": points.astype(float),
            "enclosing_radius": np.where(any_filled, outer[here, last], np.nan),
            "mean_radius": np.where(weight > 0, np.ascontiguousarray(mid * occupied).sum(axis=1) / weight, np.nan),
            "median_radius": np.where(weight > 0, mid[here, np.minimum(crossing, n - 1)], np.nan),
            "occupancy_inner": occupancy[:, 0],
            "occupancy_outer": outer_occupancy,
            "occupancy_ratio": np.where(outer_occupancy != 0, occupancy[:, 0] / outer_occupancy, np.nan),
            "rings_occupied": filled.sum(axis=1).astype(float),
        }


#: Every summary the profile is reduced to, as label and unit. Written once and
#: expanded per scaling below, so the two suffixed copies cannot drift apart.
_SUMMARIES = (
    ("max_intersections", "Peak radial crossings", "count"),
    ("critical_radius", "Radius of peak crossings", "px"),
    ("auc", "Area under the crossing profile", "count.px"),
    ("ramification_index", "Peak crossings / innermost-ring crossings", "ratio"),
    ("regression_coefficient", "Sholl decay slope, log(crossings/ring area) per unit radius", "1/px"),
    ("regression_r2", "Fit quality of the decay slope", "fraction"),
    ("regression_points", "Rings that entered the decay fit", "count"),
    ("enclosing_radius", "Outer radius of the outermost occupied ring", "px"),
    ("mean_radius", "Occupancy-weighted mean radius", "px"),
    ("median_radius", "Occupancy-weighted median radius", "px"),
    ("occupancy_inner", "Occupancy of the innermost ring", "fraction"),
    ("occupancy_outer", "Occupancy of the outermost occupied ring", "fraction"),
    ("occupancy_ratio", "Innermost / outermost ring occupancy", "ratio"),
    ("rings_occupied", "Rings holding any pixel of this cell", "count"),
)

#: What the suffix means, spelled out in every label rather than left to a
#: reader to infer from the column name. Half of these columns are the same
#: quantity measured on a different x-axis; a label that does not say which is
#: how somebody averages the two.
_SCALE_NOTE = {
    "cell": "rings dividing the cell's own reach",
    "global": "rings of one fixed width across the movie",
}


#: Long form: one row per cell per frame per scaling per ring, so ``scaling``,
#: ``ring`` and its two radii are part of the measurement rather than an index.
#: Everything takes the ``morphology`` role because a Sholl profile is a shape
#: description measured a different way, and splitting it off into its own
#: colour would make one cell's shape two colours on the same page.
PRODUCES = (
    # sholl - one row per cell per frame per scaling per ring
    Column("scaling", "Ring-width scaling", "", "morphology"),
    Column("ring", "Radial ring", "count", "morphology"),
    Column("radius_inner", "Ring inner radius", "px", "morphology"),
    Column("radius_outer", "Ring outer radius", "px", "morphology"),
    Column("ring_width", "Width of one ring", "px", "morphology"),
    Column("annulus_px", "Pixels in the ring", "px", "morphology"),
    Column("occupied_px", "Occupied pixels in the ring", "px", "morphology"),
    Column("occupancy", "Fraction of each radial ring occupied", "fraction", "morphology"),
    Column("intersections", "Boundary crossings per radial ring", "count", "morphology"),
    # sholl_reach - one row per cell per frame; these three do not depend on the
    # rings at all, being computed from raw pixel distances, so they carry no
    # scaling suffix and are unchanged by anything above.
    Column("reach_p95", "Radius containing 95% of occupied pixels", "px", "morphology"),
    Column("centre_y", "Ring centre, y", "px", "morphology"),
    Column("centre_x", "Ring centre, x", "px", "morphology"),
    Column("ring_width_scale_cell", "Ring width, cell-scaled", "px", "morphology"),
    Column("ring_width_scale_global", "Ring width, movie-scaled", "px", "morphology"),
) + tuple(
    Column(f"sholl_{name}{SUFFIX[scaling]}",
           f"{label} ({_SCALE_NOTE[scaling]})", unit, "morphology")
    for scaling in SCALINGS
    for name, label, unit in _SUMMARIES
)


WRITES = (
    Output("sholl",       grain=("identity", "frame_index", "scaling", "ring")),
    Output("sholl_reach", grain=("identity", "frame_index"), fold=True),
)


@measurement(
    name="sholl",
    description="Annular occupancy and skeleton crossings around each cell soma, "
                "at two ring widths",
    requires=("labels",),
    defaults=DEFAULTS,
    produces=PRODUCES,
    writes=WRITES,
)
def measure(context: MeasurementContext) -> dict[str, pd.DataFrame]:
    params = {**DEFAULTS, **context.module_params("sholl")}
    n_rings = int(params["n_rings"])
    if n_rings < 1:
        raise ValueError("sholl n_rings must be at least 1")

    pieces = pieces_of(context)
    if not pieces.size:
        return {"sholl": pd.DataFrame([]), "sholl_reach": pd.DataFrame([])}
    centre_y, centre_x = _centres(pieces, context.raw, str(params["centre"]))
    distances = _distances(pieces, centre_y, centre_x)
    reach_px = np.empty(pieces.size)
    for _, some, table in pieces.by_size():
        reach_px[some] = np.percentile(distances[table], 95, axis=1)

    configured_width = params.get("ring_width")
    if configured_width not in (None, "", 0, 0.0):
        # Configured spatial values are in the run's length unit. Convert back
        # only through Scale, never through a bare conversion in a figure. A
        # configured width sets the global scaling; the cell scaling is by
        # definition the cell's own reach and has nothing to configure.
        global_width = (
            float(configured_width) / context.scale.microns_per_pixel
            if context.scale.calibrated else float(configured_width)
        )
    else:
        percentile = float(params["global_reach_percentile"])
        reference = float(np.percentile(reach_px, percentile))
        global_width = reference / n_rings if reference > 0 else 1.0
    global_width = max(float(global_width), 1e-6)
    cell_width = np.where(np.isfinite(reach_px) & (reach_px > 0),
                          np.maximum(reach_px / n_rings, 1e-6), global_width)
    widths = {"cell": cell_width, "global": np.full(pieces.size, global_width)}

    annulus = _ring_areas(context.labels, pieces, centre_y, centre_x, list(widths.values()), n_rings,
                          bool(params["exclude_other_identities"]))
    skeleton = pieces.skeleton()
    hours = context.scale.hours(pieces.frame + context.source_frame_offset)
    length = context.scale.length

    profiles, summaries = [], {}
    for scaling, areas in zip(SCALINGS, annulus):
        width_px = widths[scaling]
        occupied = _occupied(distances, pieces.count, width_px, n_rings)
        edges = np.arange(n_rings + 1) * width_px[:, None]
        intersections = _crossings(skeleton, distances[skeleton.pixel], edges, pieces.size)
        with np.errstate(divide="ignore", invalid="ignore"):
            occupancy = np.where(areas > 0, occupied / areas, np.nan)
        profiles.append((edges, areas, occupied, occupancy, intersections))
        reduced = _summarise_profiles(intersections, occupied, areas, width_px)
        for name, _, unit in _SUMMARIES:
            # Radii are summarised in pixels and converted once, here, so a
            # calibrated run reports them in the same unit as every other
            # length rather than in whatever the ring arithmetic used.
            summaries[f"sholl_{name}{SUFFIX[scaling]}"] = length(reduced[name]) if unit == "px" else reduced[name]

    # One row per cell, frame, scaling and ring, in that order.
    n_scalings = len(SCALINGS)
    shape = (pieces.size, n_scalings, n_rings)

    def spread(values):
        return np.repeat(values, n_scalings * n_rings)

    def pile(index):
        return np.stack([p[index] for p in profiles], axis=1).reshape(-1)

    rows = pd.DataFrame({
        "identity": spread(pieces.label),
        "frame_index": spread(pieces.frame),
        "hours": spread(hours),
        "scaling": np.tile(np.repeat(np.array(SCALINGS, dtype=object), n_rings), pieces.size),
        "ring": np.tile(np.arange(n_rings), pieces.size * n_scalings),
        "radius_inner": length(np.stack([p[0][:, :-1] for p in profiles], axis=1).reshape(-1)),
        "radius_outer": length(np.stack([p[0][:, 1:] for p in profiles], axis=1).reshape(-1)),
        "ring_width": length(np.broadcast_to(np.stack([widths[s] for s in SCALINGS], axis=1)[:, :, None],
                                             shape).reshape(-1)),
        "annulus_px": pile(1),
        "occupied_px": pile(2),
        "occupancy": pile(3),
        "intersections": pile(4),
    })
    reach_rows = pd.DataFrame({
        "identity": pieces.label,
        "frame_index": pieces.frame,
        "hours": hours,
        "reach_p95": length(reach_px),
        "centre_y": centre_y,
        "centre_x": centre_x,
        "ring_width_scale_cell": length(cell_width),
        "ring_width_scale_global": length(widths["global"]),
        **summaries,
    })
    return {"sholl": rows, "sholl_reach": reach_rows}
