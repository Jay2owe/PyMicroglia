"""Shape of each cell in each frame.

Microglial activation state is read off shape: a resting cell is a small soma
with long thin branches, so it has a large perimeter for its area, low
solidity and many skeleton endpoints. An activated cell rounds up - perimeter
falls, solidity rises, branches disappear. Every column here is a different way
of asking that same question, and they are kept side by side because different
papers use different ones.

One everyday comparison: solidity is how much of a rubber band stretched around
the cell is actually filled by the cell. A starfish has low solidity; a pebble
has high solidity.

Ported from Motion's ``analysis/modules/morphology.py`` on 2026-09-21 (stage 04 of the Motion port); the arithmetic is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from pymicroglia.measure.context import MeasurementContext
from pymicroglia.measure.declare import Column, Output, measurement
from pymicroglia.measure.piece_shapes import branch_table, region_shapes, skeleton_counts
from pymicroglia.measure.pieces import Pieces, column, exact_limit, pieces_of

#: Bumped when this module's arithmetic changes; recorded in the run record.
METHOD_VERSION = "2026-09-21-morphology-v1"

DEFAULTS = {
    "compute_skeleton": True,
    "min_area_px_for_skeleton": 12,
    # Below this area a region is a label fragment, not a cell: its perimeter is
    # a handful of pixels, so shape ratios built on perimeter blow up. The row is
    # kept and flagged rather than dropped, so nothing disappears silently.
    "min_area_px_for_shape_ratios": 8,
    # No real outline can be rounder than a circle. Anything above this is the
    # discrete perimeter estimator failing, which it does when an identity is
    # scattered into disconnected specks in one frame. Those rows keep their
    # area and their component count and lose only the ratios built on
    # perimeter, so the failure is visible instead of being plotted.
    "max_plausible_circularity": 1.15,
}

_NEIGHBOURS = np.ones((3, 3), dtype=np.uint8)


def skeleton_stats(mask: np.ndarray, skeleton: np.ndarray | None = None) -> dict:
    """Length and branching of the cell's medial skeleton.

    ``skeleton_px`` is a process-length proxy: the number of pixels left when
    the cell is thinned to a one-pixel-wide line drawing. ``endpoints`` are
    process tips, ``junctions`` are branch points.

    ``skeleton_branches`` counts the pieces left when every junction *pixel* is
    removed, which under-counts wherever a junction is a cluster rather than a
    point - on the pinned movie, 88.8% of them. It is kept exactly as it was
    because ``regimes`` clusters on it and changing it would move every regime
    in every run. ``branch_count``, beside it, is the cluster-contracted count
    from ``branch_geometry``, and the two are not the same number.
    """
    if skeleton is None:
        skeleton = skeletonize(mask)
    total = int(skeleton.sum())
    if total == 0:
        return {"skeleton_px": 0, "skeleton_endpoints": 0, "skeleton_junctions": 0,
                "skeleton_branches": 0}

    degree = ndi.convolve(skeleton.astype(np.uint8), _NEIGHBOURS, mode="constant") - skeleton
    endpoints = int(((degree == 1) & skeleton).sum())
    junctions = int(((degree >= 3) & skeleton).sum())

    segments = skeleton & ~((degree >= 3) & skeleton)
    branches = int(ndi.label(segments, structure=np.ones((3, 3)))[1])

    return {
        "skeleton_px": total,
        "skeleton_endpoints": endpoints,
        "skeleton_junctions": junctions,
        "skeleton_branches": branches,
    }


def _skeleton_graph(skeleton: np.ndarray) -> tuple[np.ndarray, list[list[int]], np.ndarray]:
    """Every skeleton pixel, who it touches, and how many that is."""
    coordinates = np.argwhere(skeleton)
    lookup = {(int(y), int(x)): i for i, (y, x) in enumerate(coordinates)}
    neighbours: list[list[int]] = [[] for _ in coordinates]
    for index, (y, x) in enumerate(coordinates):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                other = lookup.get((int(y) + dy, int(x) + dx))
                if other is not None:
                    neighbours[index].append(other)
    degree = np.array([len(entry) for entry in neighbours], dtype=int)
    return coordinates, neighbours, degree


def branch_geometry(skeleton: np.ndarray, anchor: tuple[float, float]) -> list[dict]:
    """One row per branch of the cell's stick figure, with no length filter.

    **Why the junctions are contracted first.** Where two processes meet, the
    thinned skeleton almost never leaves a single pixel: on the pinned movie
    88.8% of branch points are clusters of two or more. Cutting the skeleton at
    every junction pixel - which is what a naive split does, and what
    ``skeleton_stats.skeleton_branches`` still does - therefore deletes the
    shortest branches outright, and the branch count comes to depend on how
    thick the join happened to be. Each cluster is collapsed to one node here,
    so a two-pixel branch between two fat junctions survives to be counted.

    **No minimum length, on purpose.** A median cell in this dataset is 11 px
    across and its branches are around 2 px long, so any floor that excludes
    thinning artefacts also excludes most real branches - at 3 px the average
    cell has 1.6 left. Rather than choose that floor here, every branch is
    written out with its length and its position, and whoever reads the table
    filters it themselves: by length, or by keeping only the larger cells. The
    per-cell-frame summaries beside it are computed over *all* branches, so
    ``mean_branch_px`` is an average over a handful of mostly-tiny segments and
    should be read with ``branch_count`` next to it.

    ``branch_px`` is the distance walked along the branch (diagonal steps count
    as sqrt 2); ``branch_pixels`` is how many pixels that path passes through.
    They differ by about one at this scale, which is why both are here.
    """
    coordinates, neighbours, degree = _skeleton_graph(skeleton)
    if len(coordinates) == 0:
        return []

    # Junction clusters become one node each; every tip becomes a node of its own.
    is_junction = degree >= 3
    cluster = np.full(len(coordinates), -1, dtype=int)
    clusters = 0
    for index in range(len(coordinates)):
        if not is_junction[index] or cluster[index] >= 0:
            continue
        stack = [index]
        cluster[index] = clusters
        while stack:
            current = stack.pop()
            for other in neighbours[current]:
                if is_junction[other] and cluster[other] < 0:
                    cluster[other] = clusters
                    stack.append(other)
        clusters += 1

    node_of: dict[int, int] = {i: int(cluster[i]) for i in range(len(coordinates))
                               if cluster[i] >= 0}
    tips: set[int] = set()
    for index in range(len(coordinates)):
        if degree[index] <= 1:
            node_of[index] = clusters + len(tips)
            tips.add(node_of[index])

    def step(a: int, b: int) -> float:
        return float(np.hypot(*(coordinates[a] - coordinates[b])))

    paths: list[list[int]] = []
    walked: set[tuple[int, int]] = set()
    for start in sorted(node_of):
        for first in neighbours[start]:
            if node_of.get(first) == node_of[start] or (start, first) in walked:
                continue
            path = [start, first]
            previous, current = start, first
            while current not in node_of:
                onward = [j for j in neighbours[current] if j != previous]
                if not onward:
                    break
                previous, current = current, onward[0]
                path.append(current)
            walked.add((start, first))
            if current in node_of and len(path) > 1:
                walked.add((current, path[-2]))
            paths.append(path)

    # A closed loop has no tips and no junctions, so nothing above seeds a walk.
    if not paths and len(coordinates) > 1:
        paths = [list(range(len(coordinates)))]

    # How many junctions from the root each node is. The root is the node
    # nearest the cell's own centre, so order 0 is a branch leaving the body.
    ends = {}
    for number, path in enumerate(paths):
        first, last = node_of.get(path[0]), node_of.get(path[-1])
        ends[number] = (first, last)
    adjacency: dict[int, set[int]] = {}
    for first, last in ends.values():
        for a, b in ((first, last), (last, first)):
            if a is not None:
                adjacency.setdefault(a, set())
                if b is not None:
                    adjacency[a].add(b)
    root = None
    if node_of:
        nearest = min(node_of, key=lambda i: float(
            np.hypot(coordinates[i][0] - anchor[0], coordinates[i][1] - anchor[1])))
        root = node_of[nearest]
    order: dict[int, int] = {}
    if root is not None:
        order[root] = 0
        frontier = [root]
        while frontier:
            nxt = []
            for node in frontier:
                for other in adjacency.get(node, ()):
                    if other not in order:
                        order[other] = order[node] + 1
                        nxt.append(other)
            frontier = nxt

    rows: list[dict] = []
    for number, path in enumerate(paths):
        length = sum(step(path[i], path[i + 1]) for i in range(len(path) - 1))
        first, last = ends[number]
        depths = [order[node] for node in (first, last) if node in order]
        far = max(
            float(np.hypot(coordinates[end][0] - anchor[0], coordinates[end][1] - anchor[1]))
            for end in (path[0], path[-1])
        )
        rows.append(
            {
                "branch": number,
                "branch_px": length,
                "branch_pixels": len(path),
                "branch_order": min(depths) if depths else np.nan,
                "branch_is_tip": bool({first, last} & tips),
                "branch_end_distance_px": far,
            }
        )
    return rows


def _anchor(mask: np.ndarray, signal: np.ndarray | None) -> tuple[tuple[float, float], bool]:
    """Where the cell body is, and whether that point is inside the outline.

    The brightness-weighted centre when there is a raw stack - for these
    reporters the signal piles up in the soma - and the plain centroid when
    there is not, so a movie without ``raw`` still gets branch orders. The flag
    matters because a C-shaped cell can put its own centre outside itself, which
    on the pinned movie happens in about 3% of cell-frames; the branch orders
    are then measured from a point the cell does not occupy.
    """
    if signal is not None and np.any(signal > 0):
        centre = ndi.center_of_mass(np.where(mask, signal, 0.0))
    else:
        centre = ndi.center_of_mass(mask)
    y, x = float(centre[0]), float(centre[1])
    row, column = int(round(y)), int(round(x))
    inside = (
        0 <= row < mask.shape[0] and 0 <= column < mask.shape[1] and bool(mask[row, column])
    )
    return (y, x), inside


def _image(pieces: Pieces, index: int) -> np.ndarray:
    """One piece as a true/false image of its own box."""
    out = np.zeros((int(pieces.y1[index] - pieces.y0[index]), int(pieces.x1[index] - pieces.x0[index])), dtype=bool)
    own = slice(pieces.start[index], pieces.start[index] + pieces.count[index])
    out[pieces.y[own] - pieces.y0[index], pieces.x[own] - pieces.x0[index]] = True
    return out


def _anchors(pieces: Pieces, raw: np.ndarray | None, wanted: np.ndarray):
    """:func:`_anchor` of every wanted piece, in rows and columns of its own box."""
    y = (pieces.sum_y - pieces.y0 * pieces.count) / pieces.count
    x = (pieces.sum_x - pieces.x0 * pieces.count) / pieces.count
    inside = np.zeros(pieces.size, dtype=bool)
    alone = np.zeros(pieces.size, dtype=bool)
    if raw is not None:
        values = pieces.values(raw)
        start, count = pieces.start, pieces.count
        limit = exact_limit(values, start)
        down = values * (pieces.y - np.repeat(pieces.y0, count))
        along = values * (pieces.x - np.repeat(pieces.x0, count))
        total = np.add.reduceat(values, start)
        # With a value below zero the running sum could pass the final one.
        exact = (np.minimum.reduceat(values, start) >= 0) & (total > 0)
        down, along = np.add.reduceat(down, start), np.add.reduceat(along, start)
        exact &= np.maximum(total, np.maximum(down, along)) < limit
        y[exact], x[exact] = down[exact] / total[exact], along[exact] / total[exact]
        alone = wanted & ~exact
        for index in np.flatnonzero(alone):
            box = np.s_[pieces.y0[index]:pieces.y1[index], pieces.x0[index]:pieces.x1[index]]
            (y[index], x[index]), inside[index] = _anchor(
                _image(pieces, index), raw[pieces.frame[index]][box].astype(np.float64))
    rest = np.flatnonzero(wanted & ~alone)
    row, col = np.rint(y[rest]).astype(np.int64), np.rint(x[rest]).astype(np.int64)
    within = ((row >= 0) & (row < (pieces.y1 - pieces.y0)[rest])
              & (col >= 0) & (col < (pieces.x1 - pieces.x0)[rest]))
    rest, row, col = rest[within], row[within], col[within]
    inside[rest] = pieces.labels[pieces.frame[rest], row + pieces.y0[rest], col + pieces.x0[rest]] == pieces.label[rest]
    return y, x, inside


def _square(values: np.ndarray) -> np.ndarray:
    """``float(v) ** 2`` of each value, which Python takes from the C library."""
    return np.array([v ** 2 for v in values.tolist()])


def _equivalent_diameter(areas: np.ndarray) -> np.ndarray:
    """``regionprops``' diameter of the circle of the same area, one power per distinct area."""
    distinct, where = np.unique(areas, return_inverse=True)
    return np.array([(4 * (np.int64(a) * 1.0) / np.pi) ** (1 / 2) for a in distinct])[where]


def _branch_summary(branches: dict[str, np.ndarray], size: int, drawn: np.ndarray) -> dict[str, np.ndarray]:
    """The per-cell-frame account of its branches; an average over none is blank."""
    owner = branches["piece"]
    count = np.bincount(owner, minlength=size)
    start = np.cumsum(count) - count
    lengths, orders = branches["branch_px"], branches["branch_order"]
    longest, mean, median, deepest = (np.full(size, np.nan) for _ in range(4))
    total = np.zeros(size)
    for n in np.unique(count[count > 0]):
        some = np.flatnonzero(count == n)
        table = lengths[start[some][:, None] + np.arange(n)]
        longest[some], mean[some] = table.max(axis=1), table.mean(axis=1)
        median[some], total[some] = np.median(table, axis=1), table.sum(axis=1)
        deepest[some] = np.fmax.reduce(orders[start[some][:, None] + np.arange(n)], axis=1)
    return {
        "branch_count": column(count, drawn),
        "longest_branch_px": longest,
        "mean_branch_px": mean,
        "median_branch_px": median,
        "total_branch_px": column(total, drawn),
        "tip_branch_count": column(np.bincount(owner[branches["branch_is_tip"]], minlength=size), drawn),
        "max_branch_order": deepest,
    }


#: What this module writes, and how the rest of the package should say it. The
#: centroid is declared identically by ``motility``, which writes it too; the
#: join keeps one copy and both have to mean the same thing by it.
PRODUCES = (
    Column("centroid_y", "Centroid, y", "px", "morphology"),
    Column("centroid_x", "Centroid, x", "px", "morphology"),
    Column("area_px", "Area", "px", "morphology"),
    Column("perimeter_px", "Perimeter", "px", "morphology"),
    Column("convex_area_px", "Convex area", "px", "morphology"),
    Column("equivalent_diameter_px", "Equivalent diameter", "px", "morphology"),
    Column("major_axis_px", "Major axis", "px", "morphology"),
    Column("minor_axis_px", "Minor axis", "px", "morphology"),
    Column("orientation_rad", "Orientation", "rad", "morphology"),
    Column("eccentricity", "Eccentricity", "0-1", "morphology"),
    Column("solidity", "Solidity", "0-1", "morphology"),
    Column("extent", "Extent", "0-1", "morphology"),
    Column("euler_number", "Euler number", "count", "morphology"),
    Column("circularity", "Circularity", "0-1", "morphology"),
    Column("ramification_index", "Ramification", "perimeter for area", "morphology"),
    Column("aspect_ratio", "Aspect ratio", "ratio", "morphology"),
    Column("is_fragment", "Fragment of a cell", "0 or 1", "morphology"),
    Column("n_components", "Disconnected pieces", "count", "morphology"),
    Column("shape_ratios_valid", "Shape ratios usable", "0 or 1", "morphology"),
    Column("touches_border", "Touches the field edge", "0 or 1", "morphology"),
    Column("skeleton_px", "Skeleton length", "px", "morphology"),
    Column("skeleton_endpoints", "Process tips", "count", "morphology"),
    Column("skeleton_junctions", "Branch points", "count", "morphology"),
    Column("skeleton_branches", "Process branches", "count", "morphology"),
    Column("soma_centre_inside", "Cell body centre falls inside the outline", "0 or 1", "morphology"),
    # Branch geometry, summarised per cell-frame. Every one of these is over
    # *all* branches with no minimum length, so read them with `branch_count`
    # beside them - see `branch_geometry` for why there is no floor.
    Column("branch_count", "Process branches, junction clusters contracted", "count", "morphology"),
    Column("longest_branch_px", "Longest process branch", "px", "morphology"),
    Column("mean_branch_px", "Process branch length, mean", "px", "morphology"),
    Column("median_branch_px", "Process branch length, median", "px", "morphology"),
    Column("total_branch_px", "Process branch length, total", "px", "morphology"),
    Column("tip_branch_count", "Branches ending in a free tip", "count", "morphology"),
    Column("max_branch_order", "Junctions from the body to the furthest branch", "count", "morphology"),
    # branches - one row per branch per cell per frame
    Column("branch", "Which branch of this cell-frame", "identifier", "reference"),
    Column("branch_px", "Length walked along the branch", "px", "morphology"),
    Column("branch_pixels", "Pixels the branch passes through", "count", "morphology"),
    Column("branch_order", "Junctions between this branch and the body", "count", "morphology"),
    Column("branch_is_tip", "Branch ends in a free tip", "0 or 1", "morphology"),
    Column("branch_end_distance_px", "Far end of the branch from the body", "px", "morphology"),
)


#: ``branches`` is a file of its own, not a fold: one row per branch is a finer
#: grain than any roll-up has. It is written unfiltered so that choosing a
#: minimum branch length stays the reader's decision rather than this module's.
WRITES = (
    Output("morphology", grain=("identity", "frame_index"), fold=True),
    Output("branches",   grain=("identity", "frame_index", "branch")),
)


@measurement(
    name="morphology",
    description="Per-cell shape: area, perimeter, circularity, solidity and skeleton branching",
    requires=("labels",),
    defaults=DEFAULTS,
    produces=PRODUCES,
    writes=WRITES,
)
def measure(context: MeasurementContext) -> dict[str, pd.DataFrame]:
    params = {**DEFAULTS, **context.module_params("morphology")}
    scale = context.scale
    pieces = pieces_of(context)
    if not pieces.size:
        # What an empty list of rows always did here: there is no table to sort.
        raise KeyError("identity")
    shapes = region_shapes(pieces)
    area = pieces.count.astype(float)
    perimeter, minor = shapes["perimeter"], shapes["axis_minor_length"]
    major = shapes["axis_major_length"]
    is_fragment = area < params["min_area_px_for_shape_ratios"]
    with np.errstate(divide="ignore", invalid="ignore"):
        circularity = np.where(perimeter > 0, 4.0 * np.pi * area / _square(perimeter), np.nan)
        shape_ratios_valid = (~is_fragment & (perimeter > 0) & np.isfinite(circularity)
                              & (circularity <= params["max_plausible_circularity"]))
        columns = {
            "identity": pieces.label,
            "frame_index": pieces.frame,
            "centroid_y": pieces.centre_y,
            "centroid_x": pieces.centre_x,
            "area_px": area,
            "perimeter_px": perimeter,
            "convex_area_px": shapes["area_convex"],
            "equivalent_diameter_px": _equivalent_diameter(pieces.count),
            "major_axis_px": major,
            "minor_axis_px": minor,
            "orientation_rad": shapes["orientation"],
            "eccentricity": shapes["eccentricity"],
            "solidity": area / shapes["area_convex"],
            "extent": area / ((pieces.y1 - pieces.y0) * (pieces.x1 - pieces.x0)),
            "euler_number": shapes["euler_number"],
            "circularity": np.where(shape_ratios_valid, circularity, np.nan),
            # Perimeter for a given area, normalised so a disc is 1.
            "ramification_index": np.where(shape_ratios_valid, perimeter / (2.0 * np.sqrt(np.pi * area)), np.nan),
            "aspect_ratio": np.where(minor > 0, major / minor, np.nan),
            "is_fragment": is_fragment,
            "n_components": shapes["n_components"],
            "shape_ratios_valid": shape_ratios_valid,
            "touches_border": ((pieces.y0 == 0) | (pieces.x0 == 0)
                               | (pieces.y1 == pieces.shape[0]) | (pieces.x1 == pieces.shape[1])),
        }

    drawn = (area >= params["min_area_px_for_skeleton"]) & bool(params["compute_skeleton"])
    branches = None
    if drawn.any():
        for name, values in skeleton_counts(pieces).items():
            columns[name] = column(values, drawn)
        # The anchor the branch orders are measured from: the cell body, taken
        # from the raw signal where there is one, in the cell's own box.
        anchor_y, anchor_x, inside = _anchors(pieces, context.raw, drawn)
        columns["soma_centre_inside"] = column(inside, drawn)
        branches = branch_table(pieces, drawn, anchor_y, anchor_x,
                                lambda index: branch_geometry(
                                    skeletonize(_image(pieces, index)), (anchor_y[index], anchor_x[index])))
        columns.update(_branch_summary(branches, pieces.size, drawn))
    else:
        for name in ("skeleton_px", "skeleton_endpoints", "skeleton_junctions", "skeleton_branches",
                     "soma_centre_inside", "branch_count", "longest_branch_px", "mean_branch_px",
                     "median_branch_px", "total_branch_px", "tip_branch_count", "max_branch_order"):
            columns[name] = np.full(pieces.size, np.nan)

    if scale.calibrated:
        columns["area_um2"] = scale.area(area)
        columns["perimeter_um"] = scale.length(perimeter)
        columns["equivalent_diameter_um"] = scale.length(columns["equivalent_diameter_px"])
        columns["skeleton_length_um"] = scale.length(columns["skeleton_px"])

    cell_frame = pd.DataFrame(columns).sort_values(["identity", "frame_index"]).reset_index(drop=True)
    names = ["identity", "frame_index", "branch", "branch_px", "branch_pixels",
             "branch_order", "branch_is_tip", "branch_end_distance_px"]
    if branches is None or not len(branches["piece"]):
        table = pd.DataFrame([], columns=names)
    else:
        owner, order = branches["piece"], branches["branch_order"]
        table = pd.DataFrame({
            "identity": pieces.label[owner], "frame_index": pieces.frame[owner],
            **{name: branches[name] for name in names[2:]},
            "branch_order": order if np.isnan(order).any() else order.astype(np.int64)})
    branches = table.sort_values(["identity", "frame_index", "branch"]).reset_index(drop=True)
    return {"morphology": cell_frame, "branches": branches}
