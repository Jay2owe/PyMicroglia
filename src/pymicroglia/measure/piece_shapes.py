"""Shape numbers for every piece at once, equal to scikit-image's own.

``regionprops`` answers one outline per call and most of its time goes on
getting ready to. These functions work on many outlines together and give the
same bits, which ``tests/test_measure_pieces.py`` checks against it directly.
"""
from __future__ import annotations

import math

import numpy as np

from .pieces import Pieces, Sheet, in_threads, linked_components, python_sum

__all__ = ["region_shapes", "skeleton_counts", "branch_table"]

_PERIMETER_WEIGHTS = np.zeros(50, dtype=np.float64)
_PERIMETER_WEIGHTS[[5, 7, 15, 17, 25, 27]] = 1
_PERIMETER_WEIGHTS[[21, 33]] = math.sqrt(2)
_PERIMETER_WEIGHTS[[13, 23]] = (1 + math.sqrt(2)) / 2


# ------------------------------------------------------- outline properties
def region_shapes(pieces: Pieces) -> dict[str, np.ndarray]:
    """The ``regionprops`` measurements this package writes, one value per piece."""
    size = pieces.size
    out = {"perimeter": np.empty(size), "area_convex": np.empty(size),
           "euler_number": np.empty(size, dtype=np.int64), "n_components": np.empty(size, dtype=np.int64)}

    def outline(sheet):
        sheet.place()
        image = sheet.image()
        out["perimeter"][sheet.chosen] = _perimeter(sheet, image)
        out["euler_number"][sheet.chosen] = _euler(sheet, image)
        out["n_components"][sheet.chosen] = _parts(sheet, image)
        sheet.clear()

    in_threads(outline, pieces.sheets(1))
    height = pieces.y1 - pieces.y0
    order = np.argsort(height, kind="stable")
    in_threads(lambda some: out["area_convex"].__setitem__(some, _convex_area(pieces, some)),
               [order[low:low + 2000] for low in range(0, size, 2000)])
    out.update(_axes(pieces))
    return out


def _perimeter(sheet: Sheet, image: np.ndarray) -> np.ndarray:
    width = sheet.width
    flat = image.reshape(-1)
    at = sheet.at
    rim = ~(flat[at - 1] & flat[at + 1] & flat[at - width] & flat[at + width])
    border = np.zeros(len(flat), dtype=np.uint8)
    border[at[rim]] = 1
    at, owner = at[rim], sheet.owner[rim]
    code = 1 + 2 * (border[at - 1] + border[at + 1] + border[at - width] + border[at + width]) \
        + 10 * (border[at - width - 1] + border[at - width + 1] + border[at + width - 1] + border[at + width + 1])
    tiles = len(sheet.chosen)
    table = np.bincount(owner * 50 + code, minlength=tiles * 50).reshape(tiles, 50).astype(np.float64)
    return np.matmul(table[:, None, :], _PERIMETER_WEIGHTS[:, None])[:, 0, 0]


def _euler(sheet: Sheet, image: np.ndarray) -> np.ndarray:
    """Pieces minus holes, corners counting as touching, from every 2 x 2 window."""
    a, b, c, d = image[:-1, :-1], image[:-1, 1:], image[1:, :-1], image[1:, 1:]
    filled = a.view(np.uint8) + b.view(np.uint8) + c.view(np.uint8) + d.view(np.uint8)
    counted = lambda windows: sheet.per_piece(np.concatenate((windows, np.zeros((1, windows.shape[1]), bool))))  # noqa: E731
    diagonal = (filled == 2) & (a == d)
    return (counted(filled == 1) - counted(filled == 3) - 2 * counted(diagonal)) // 4


def _parts(sheet: Sheet, image: np.ndarray) -> np.ndarray:
    """How many separate parts each piece is in, corners counting as touching."""
    from scipy.ndimage import label

    numbered = label(image, structure=np.ones((3, 3)))[0].reshape(-1)[sheet.at]
    _, first = np.unique(numbered, return_index=True)
    return np.bincount(sheet.owner[first], minlength=len(sheet.chosen))


def _convex_area(pieces: Pieces, chosen: np.ndarray) -> np.ndarray:
    """Pixels whose centre lies in the convex hull of each piece's pixel edges.

    scikit-image stretches a hull round the middle of every pixel edge. Doubled,
    those corners are whole numbers, so the hull and the test for lying in it
    are exact here.
    """
    pixel = pieces.pixels(chosen)
    counts = pieces.count[chosen]
    owner = np.repeat(np.arange(len(chosen)), counts)
    y = pieces.y[pixel] - np.repeat(pieces.y0[chosen], counts)
    x = (pieces.x[pixel] - np.repeat(pieces.x0[chosen], counts)).astype(np.int64)
    starts = np.ones(len(y), dtype=bool)
    starts[1:] = (y[1:] != y[:-1]) | (owner[1:] != owner[:-1])
    begin = np.flatnonzero(starts)
    end = np.append(begin[1:], len(y)) - 1
    height = int(y.max()) + 1
    none = 1 << 40
    first = np.full((height, len(chosen)), none)
    last = np.full((height, len(chosen)), -none)
    first[y[begin], owner[begin]] = 2 * x[begin]
    last[y[begin], owner[begin]] = 2 * x[end]
    left = _hull_side(first, none)
    right = -_hull_side(-last, none)
    return np.maximum(right - left + 1, 0).sum(axis=0).astype(float)


def _hull_side(first: np.ndarray, none: int) -> np.ndarray:
    """The least whole column inside the hull on every row, from doubled left edges.

    ``first`` is ``(rows, pieces)``. Rows outside a piece come back so large
    that they count as empty.
    """
    rows, size = first.shape
    points = np.full((2 * rows + 1, size), none)
    points[1::2] = np.where(first < none, first - 1, none)
    points[0:-1:2] = first
    points[2::2] = np.minimum(points[2::2], first)
    # Lower hull of (row, column), one point at a time for all pieces together.
    stack_row = np.zeros((2 * rows + 1, size), dtype=np.int64)
    stack_col = np.zeros((2 * rows + 1, size), dtype=np.int64)
    top = np.full(size, -1)
    for row in range(2 * rows + 1):
        live = np.flatnonzero(points[row] < none)
        col = points[row, live]
        check, value = live, col
        while True:
            deep = top[check] >= 1
            check, value = check[deep], value[deep]
            if not len(check):
                break
            at = top[check]
            r1, c1 = stack_row[at, check], stack_col[at, check]
            r0, c0 = stack_row[at - 1, check], stack_col[at - 1, check]
            above = (c1 - c0) * (row - r0) >= (value - c0) * (r1 - r0)
            check, value = check[above], value[above]
            top[check] -= 1
        top[live] += 1
        stack_row[top[live], live] = row
        stack_col[top[live], live] = col
    out = np.full((rows, size), none)
    here = np.zeros(size, dtype=np.int64)
    column = np.arange(size)
    for row in range(rows):
        level = 2 * row + 1
        while True:
            move = (here + 1 <= top) & (stack_row[np.minimum(here + 1, 2 * rows), column] < level)
            if not move.any():
                break
            here += move
        low, high = stack_row[here, column], stack_row[np.minimum(here + 1, 2 * rows), column]
        inside = (here + 1 <= top) & (low <= level) & (high >= level)
        some = np.flatnonzero(inside)
        c0, c1 = stack_col[here[some], some], stack_col[here[some] + 1, some]
        span = high[some] - low[some]
        doubled = c0 * (high[some] - level) + c1 * (level - low[some])
        out[row, some] = -((-doubled) // (2 * span))
    return out


def _axes(pieces: Pieces) -> dict[str, np.ndarray]:
    """Axis lengths, eccentricity and orientation from the second moments.

    The multiplications are laid out exactly as scikit-image's own
    ``moments_central`` ends up doing them, because the last bit depends on it.
    """
    height, width = pieces.y1 - pieces.y0, pieces.x1 - pieces.x0
    mass = pieces.count.astype(np.float64)
    centre_y = (pieces.sum_y - pieces.y0 * pieces.count) / mass
    centre_x = (pieces.sum_x - pieces.x0 * pieces.count) / mass
    tensor = np.empty((pieces.size, 2, 2))
    orders = np.arange(4, dtype=np.float64)
    order = np.lexsort((width, height))
    shape = height[order] * (int(width.max(initial=0)) + 1) + width[order]
    groups = []
    for part in np.split(order, np.flatnonzero(np.diff(shape)) + 1) if len(order) else []:
        step = max(1, 4_000_000 // int(height[part[0]] * width[part[0]]))
        groups += [part[low:low + step] for low in range(0, len(part), step)]

    def work(some):
        h, w = int(height[some[0]]), int(width[some[0]])
        counts = pieces.count[some]
        pixel = pieces.pixels(some)
        image = np.zeros((len(some), h, w))
        image[np.repeat(np.arange(len(some)), counts),
              pieces.y[pixel] - np.repeat(pieces.y0[some], counts),
              pieces.x[pixel] - np.repeat(pieces.x0[some], counts)] = 1.0
        down = (np.arange(h, dtype=np.float64) - centre_y[some][:, None])[:, :, None] ** orders
        along = (np.arange(w, dtype=np.float64) - centre_x[some][:, None])[:, :, None] ** orders
        half = np.matmul(down.transpose(0, 2, 1), image)
        moments = np.matmul(along.transpose(0, 2, 1), half.transpose(0, 2, 1)).transpose(0, 2, 1)
        total, m20, m02 = moments[:, 0, 0], moments[:, 2, 0], moments[:, 0, 2]
        both = m20 + m02
        tensor[some, 0, 0] = (both - m20) / total
        tensor[some, 1, 1] = (both - m02) / total
        tensor[some, 0, 1] = tensor[some, 1, 0] = -moments[:, 1, 1] / total

    in_threads(work, groups)
    if not pieces.size:
        none = np.empty(0)
        return {"axis_major_length": none, "axis_minor_length": none, "eccentricity": none, "orientation": none}
    values = np.maximum(np.linalg.eigvalsh(tensor), 0.0)
    small, large = values.min(axis=1), values.max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        eccentricity = np.where(large == 0, 0.0, np.sqrt(1 - small / large))
    orientation = np.array([
        (math.pi / 4.0 if b < 0 else -math.pi / 4.0) if a - c == 0 else 0.5 * math.atan2(-2 * b, c - a)
        for a, b, c in zip(tensor[:, 0, 0].tolist(), tensor[:, 0, 1].tolist(), tensor[:, 1, 1].tolist())])
    return {"axis_major_length": 4 * np.sqrt(large), "axis_minor_length": 4 * np.sqrt(small),
            "eccentricity": eccentricity, "orientation": orientation}


# --------------------------------------------------------------- skeletons
def skeleton_counts(pieces: Pieces) -> dict[str, np.ndarray]:
    """Length, tips, junction pixels and junction-free runs of every skeleton."""
    skeleton = pieces.skeleton()
    per_piece = lambda chosen: np.bincount(skeleton.piece[chosen], minlength=pieces.size)  # noqa: E731
    run = skeleton.degree < 3
    link = run[skeleton.a] & run[skeleton.b]
    number = np.cumsum(run) - 1
    group = linked_components(int(run.sum()), number[skeleton.a[link]], number[skeleton.b[link]])
    _, first = np.unique(group, return_index=True)
    return {"skeleton_px": skeleton.count,
            "skeleton_endpoints": per_piece(skeleton.degree == 1),
            "skeleton_junctions": per_piece(skeleton.degree >= 3),
            "skeleton_branches": np.bincount(skeleton.piece[np.flatnonzero(run)[first]], minlength=pieces.size)}


def branch_table(pieces: Pieces, wanted: np.ndarray, anchor_y: np.ndarray, anchor_x: np.ndarray,
                 one_by_one) -> dict[str, np.ndarray]:
    """Every branch of every wanted skeleton, in the order a walk would meet them.

    Junction pixels that touch are one node, each tip is a node of its own, and
    a branch is the walk from one node to the next. Anchors are in rows and
    columns of the piece's own box. ``one_by_one(piece)`` answers the rare
    skeleton that has no node to start from, such as a closed loop.
    """
    skeleton = pieces.skeleton()
    keep = wanted[skeleton.piece]
    new = np.cumsum(keep) - 1
    pixel, piece = skeleton.pixel[keep], skeleton.piece[keep]
    y = (pieces.y[pixel] - pieces.y0[piece]).astype(np.float64)
    x = (pieces.x[pixel] - pieces.x0[piece]).astype(np.float64)
    degree = skeleton.degree[keep]
    link = keep[skeleton.a]
    a, b = new[skeleton.a[link]], new[skeleton.b[link]]
    points = len(pixel)

    # Every touching pair from both ends, by pixel and then by neighbour: the
    # order in which the walks start.
    source, target = np.concatenate((a, b)), np.concatenate((b, a))
    key = np.sort(source * max(points, 1) + target)
    source, target = np.divmod(key, max(points, 1))
    begin = np.searchsorted(source, np.arange(points))

    junction, tip = degree >= 3, degree <= 1
    both = junction[a] & junction[b]
    cluster = linked_components(points, a[both], b[both])
    node = np.where(junction, cluster, np.where(tip, points + np.arange(points), -1))

    start = np.flatnonzero((node[source] >= 0) & (node[source] != node[target]))
    diagonal = float(np.hypot(1.0, 1.0))

    def step(p, q):
        return np.where((y[p] != y[q]) & (x[p] != x[q]), diagonal, 1.0)

    before, now = source[start], target[start]
    length = python_sum(step(before, now))
    pixels = np.full(len(start), 2)
    moving = np.flatnonzero(node[now] < 0)
    while len(moving):
        here, came = now[moving], before[moving]
        one, two = target[begin[here]], target[begin[here] + 1]
        onward = np.where(one != came, one, two)
        length.add(moving, step(here, onward))
        pixels[moving] += 1
        before[moving], now[moving] = here, onward
        moving = moving[node[onward] < 0]
    # A branch is met from both of its ends; the first meeting is the one kept.
    back = np.searchsorted(key, now * max(points, 1) + before)
    first = start < back
    start, now, pixels = start[first], now[first], pixels[first]
    length = length.result()[first]
    origin = source[start]
    owner = piece[origin]

    # The root is the node nearest the anchor: a tie goes to a junction, then
    # to the earlier pixel. Each branch is as many junctions out as its nearer end.
    away = np.hypot(y - anchor_y[piece], x - anchor_x[piece])
    noded = np.flatnonzero(node >= 0)
    ranked = noded[np.lexsort((noded, ~junction[noded], away[noded], piece[noded]))]
    _, head = np.unique(piece[ranked], return_index=True)
    depth = np.full(2 * points, -1)
    depth[node[ranked[head]]] = 0
    end_a, end_b = node[origin], node[now]
    level = 0
    while True:
        grown = np.concatenate((end_b[(depth[end_a] == level) & (depth[end_b] < 0)],
                                end_a[(depth[end_b] == level) & (depth[end_a] < 0)]))
        if not len(grown):
            break
        level += 1
        depth[grown] = level
    # Both ends of a branch are joined by it, so both have a depth or neither has.
    order = np.where(depth[end_a] >= 0, np.minimum(depth[end_a], depth[end_b]), np.nan) if len(end_a) \
        else np.empty(0)
    columns = {
        "piece": owner,
        "branch_px": length,
        "branch_pixels": pixels,
        "branch_order": order,
        "branch_is_tip": tip[origin] | tip[now],
        "branch_end_distance_px": np.maximum(away[origin], away[now]),
    }
    walked = np.bincount(owner, minlength=pieces.size) > 0
    looped = np.flatnonzero(wanted & ~walked & (skeleton.count > 1))
    if len(looped):
        extra = [(index, row) for index in looped for row in one_by_one(index)]
        columns = {name: np.concatenate((values, np.array(
            [index if name == "piece" else row[name] for index, row in extra], dtype=values.dtype)))
            for name, values in columns.items()}
        order = np.argsort(columns["piece"], kind="stable")
        columns = {name: values[order] for name, values in columns.items()}
    owner = columns["piece"]
    count = np.bincount(owner, minlength=pieces.size)
    columns["branch"] = np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)
    return columns
