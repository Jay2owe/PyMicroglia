"""Every cell of every frame as a list of its own pixels.

A measurement asks about one cell in one frame at a time, and the direct way to
answer reads the whole image for each of them. The cost is then the image area
multiplied by the number of cells. Here each image is read once and split into
*pieces*, one per cell per frame, so a module only touches a cell's own pixels.

Shape work puts many pieces on one sheet, stacked with an empty margin between
them, so one image operation covers all of them. Everything here reproduces the
arithmetic of the direct route bit for bit; where the order of a sum could
change the last bit, the direct route is taken instead.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from functools import cached_property

import numpy as np

from .._frame_reader import FileStack, held_open
from .._threads import calculating_threads

__all__ = ["Pieces", "Sheet", "pieces_of", "shared", "in_threads", "frames_at_once", "frames_read_together",
           "identities_in", "blocks", "ragged",
           "column", "exact_limit", "disk_reach", "ring_pixels", "pixels_within",
           "python_sum", "nearest_cell_sizes", "nearest_other_cell", "linked_components", "links_between"]

#: How many threads share image work. NumPy and SciPy release the interpreter
#: lock for the heavy part; beyond this many the small steps between dominate.
THREADS = max(1, min(8, os.cpu_count() or 1))


def in_threads(function, items, threads: int | None = None) -> list:
    """``[function(item) for item in items]`` on threads, results in order."""
    if isinstance(items, FileStack):
        # Each thread reads its own frames, so the stack is never in memory together.
        stack = items
        return in_threads(lambda index: function(stack[index]), range(len(stack)), threads)
    items = list(items)
    count = min(THREADS if threads is None else threads, len(items))
    if count <= 1:
        return [function(item) for item in items]
    with calculating_threads(count) as pool:
        return list(pool.map(function, items))


def frames_at_once(shape) -> int:
    """How many images of this shape to hold together while reading a movie."""
    each = max(1, int(shape[0]) * int(shape[1]))
    return max(1, min(33_000_000 // each, max(THREADS, min(64, 4_200_000 // each))))


def frames_read_together(shape) -> int:
    """How many images of this shape to read at once where threads then share out their cells."""
    return max(2 * frames_at_once(shape), 33_000_000 // max(1, int(shape[0]) * int(shape[1])))


def identities_in(labels) -> list[int]:
    """Every cell number present in a label stack, in order."""
    found: set[int] = set()
    for some in in_threads(lambda frame: np.unique(frame).tolist(), labels):
        found.update(some)
    return sorted(int(value) for value in found if value > 0)


def ragged(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """``concatenate([arange(s, s + n) for s, n in zip(starts, counts)])``."""
    counts = np.asarray(counts, dtype=np.int64)
    total = int(counts.sum())
    if not total:
        return np.empty(0, dtype=np.int64)
    ends = np.cumsum(counts)
    return np.arange(total) + np.repeat(np.asarray(starts, dtype=np.int64) - (ends - counts), counts)


def blocks(weights: np.ndarray, target: float) -> list[slice]:
    """Consecutive slices of about ``target`` total weight each."""
    if not len(weights):
        return []
    group = (np.cumsum(weights) - 1) // max(float(target), 1.0)
    cuts = np.flatnonzero(np.diff(group)) + 1
    edges = [0, *cuts.tolist(), len(weights)]
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def column(values: np.ndarray, present: np.ndarray | None = None) -> np.ndarray:
    """A column typed as pandas types a list with gaps: whole numbers become floats."""
    if present is None or present.all():
        return values
    if values.dtype == bool:
        out = np.empty(len(values), dtype=object)
        out[:] = values.tolist()
        out[~present] = np.nan
        return out if present.any() else np.full(len(values), np.nan)
    out = values.astype(float)
    out[~present] = np.nan
    return out


def _fixed(array: np.ndarray) -> np.ndarray:
    """The same array, which now refuses to be overwritten."""
    array.setflags(write=False)
    return array


class Pieces:
    """All pixels of a ``(frame, row, column)`` label stack, grouped by cell.

    Pieces run by frame and then by label; pixels inside a piece keep the order
    they have in the image.
    """

    def __init__(self, labels: np.ndarray):
        self.labels = labels
        self.shape = tuple(int(v) for v in labels.shape[1:])
        width = self.shape[1]

        def split(index):
            image = np.asarray(labels[index]).reshape(-1)
            position = np.flatnonzero(image)
            value = image[position]
            order = np.argsort(value, kind="stable")
            position, value = position[order], value[order]
            first = np.flatnonzero(np.concatenate(([True], value[1:] != value[:-1]))) if len(value) \
                else np.empty(0, dtype=np.int64)
            row, col = np.divmod(position, width)
            return row.astype(np.int32), col.astype(np.int32), value[first].astype(np.int64), \
                np.diff(np.append(first, len(value)))

        parts = in_threads(split, range(len(labels)))

        def join(i, kind):
            return np.concatenate([p[i] for p in parts]) if parts else np.empty(0, kind)

        self.y, self.x = join(0, np.int32), join(1, np.int32)
        self.label, self.count = join(2, np.int64), join(3, np.int64)
        self.frame = np.repeat(np.arange(len(parts)), [len(p[2]) for p in parts])
        self.start = np.cumsum(self.count) - self.count
        self.size = len(self.count)
        if self.size:
            self.sum_y = np.add.reduceat(self.y, self.start, dtype=np.int64)
            self.sum_x = np.add.reduceat(self.x, self.start, dtype=np.int64)
            self.y0, self.y1 = self.y[self.start].astype(np.int64), self.y[self.start + self.count - 1] + 1
            self.x0 = np.minimum.reduceat(self.x, self.start).astype(np.int64)
            self.x1 = np.maximum.reduceat(self.x, self.start).astype(np.int64) + 1
        else:
            self.sum_y = self.sum_x = self.y0 = self.y1 = self.x0 = self.x1 = np.empty(0, dtype=np.int64)
        self._kept: dict = {}
        # Every measurement module reads these same arrays.
        for name in ("y", "x", "label", "count", "frame", "start", "sum_y", "sum_x", "y0", "y1", "x0", "x1"):
            _fixed(getattr(self, name))

    @cached_property
    def centre_y(self) -> np.ndarray:
        return _fixed(self.sum_y / self.count)

    @cached_property
    def centre_x(self) -> np.ndarray:
        return _fixed(self.sum_x / self.count)

    def kept(self, name: str, build):
        """``build()``, worked out once and kept with these pieces."""
        if name not in self._kept:
            self._kept[name] = build()
        return self._kept[name]

    def pixels(self, chosen) -> np.ndarray:
        """Where the pixels of the chosen pieces sit in ``y`` and ``x``."""
        return ragged(self.start[chosen], self.count[chosen])

    def values(self, stack: np.ndarray) -> np.ndarray:
        """One value of an image stack per pixel, as 64-bit floats, in piece order."""
        if not isinstance(stack, FileStack):
            return self._values(stack, np.float64)
        # Several modules ask this of the same file, which cannot change under them.
        source, held = self.kept("values", lambda: (stack, _fixed(self._values(stack, stack.dtype))))
        return (held if source is stack else self._values(stack, stack.dtype)).astype(np.float64)

    def _values(self, stack, dtype) -> np.ndarray:
        out = np.empty(len(self.y), dtype=dtype)
        edges = np.append(self.start, len(self.y))[np.searchsorted(self.frame, np.arange(len(self.labels) + 1))]

        def read(index):
            a, b = edges[index], edges[index + 1]
            if b > a:
                out[a:b] = np.asarray(stack[index])[self.y[a:b], self.x[a:b]]
        in_threads(read, range(len(self.labels)))
        return out

    def by_size(self, chosen: np.ndarray | None = None):
        """``(pixels each, pieces, pixel index table)`` for pieces of one size at a time."""
        chosen = np.arange(self.size) if chosen is None else np.asarray(chosen)
        order = chosen[np.argsort(self.count[chosen], kind="stable")]
        if not len(order):
            return
        sizes = self.count[order]
        for part in np.split(order, np.flatnonzero(np.diff(sizes)) + 1):
            n = int(self.count[part[0]])
            for low in range(0, len(part), max(1, 2_000_000 // n)):
                some = part[low:low + max(1, 2_000_000 // n)]
                yield n, some, self.start[some][:, None] + np.arange(n)

    def totals(self, stack: np.ndarray) -> np.ndarray:
        """Total of an image stack over every piece; blank where any pixel is not a number."""
        values = self.values(stack)
        out = np.empty(self.size)
        for _, some, table in self.by_size():
            light = values[table]
            out[some] = np.where(np.isfinite(light).all(axis=1), light.sum(axis=1), np.nan)
        return out

    def native_totals(self, stack: np.ndarray) -> np.ndarray:
        """``np.sum(image[cell], dtype=float64)`` of every piece, added in the stack's own type."""
        out = np.empty(self.size)
        edges = np.searchsorted(self.frame, np.arange(len(self.labels) + 1))

        def add(index):
            a, b = edges[index], edges[index + 1]
            if b > a:
                base = self.start[a]
                stop = self.start[b - 1] + self.count[b - 1]
                values = np.asarray(stack[index])[self.y[base:stop], self.x[base:stop]]
                starts = (self.start[a:b] - base).tolist()
                for piece, low, n in zip(range(a, b), starts, self.count[a:b].tolist()):
                    out[piece] = np.sum(values[low:low + n], dtype=np.float64)
        in_threads(add, range(len(self.labels)))
        return out

    def sheets(self, pad: int, chosen: np.ndarray | None = None, target: int = 400_000):
        """The chosen pieces on sheets of about ``target`` pixels, similar widths together."""
        chosen = np.arange(self.size) if chosen is None else np.asarray(chosen)
        width = (self.x1 - self.x0)[chosen]
        order = chosen[np.argsort(width, kind="stable")]
        area = ((self.x1 - self.x0)[order] + 2 * pad) * ((self.y1 - self.y0)[order] + 2 * pad)
        return [Sheet(self, order[part], pad) for part in blocks(area, target)]

    # ------------------------------------------------------------ skeletons
    def skeleton(self) -> "Skeletons":
        return self.kept("skeleton", lambda: Skeletons(self))


class Sheet:
    """Some pieces stacked on one image, each inside its own empty margin."""

    def __init__(self, pieces: Pieces, chosen: np.ndarray, pad: int):
        self.pieces, self.chosen, self.pad = pieces, chosen, pad
        height = (pieces.y1 - pieces.y0)[chosen] + 2 * pad
        self.width = int((pieces.x1 - pieces.x0)[chosen].max()) + 2 * pad
        self.first = np.cumsum(height) - height
        self.height = height
        self.rows = int(height.sum())

    def place(self) -> None:
        """Work out where every pixel lands; done on the thread that uses it."""
        p, chosen = self.pieces, self.chosen
        self.pixel = p.pixels(chosen)
        counts = p.count[chosen]
        self.start = np.cumsum(counts) - counts
        self.owner = np.repeat(np.arange(len(chosen)), counts)
        row_shift = self.first - p.y0[chosen] + self.pad
        col_shift = self.pad - p.x0[chosen]
        self.at = (p.y[self.pixel] + np.repeat(row_shift, counts)) * self.width \
            + p.x[self.pixel] + np.repeat(col_shift, counts)

    def clear(self) -> None:
        """Forget where the pixels land, once the sheet has been read."""
        del self.pixel, self.start, self.owner, self.at

    def image(self) -> np.ndarray:
        out = np.zeros(self.rows * self.width, dtype=bool)
        out[self.at] = True
        return out.reshape(self.rows, self.width)

    def per_piece(self, image: np.ndarray) -> np.ndarray:
        """How many pixels of a true/false sheet belong to each piece's tile."""
        return np.add.reduceat(np.count_nonzero(image, axis=1), self.first)

    def field(self, at: np.ndarray):
        """Tile number, image row and image column of positions on the sheet."""
        row, col = np.divmod(at, self.width)
        tile = np.repeat(np.arange(len(self.chosen)), self.height)[row]
        p = self.pieces
        return (tile, row - self.first[tile] - self.pad + p.y0[self.chosen][tile],
                col - self.pad + p.x0[self.chosen][tile])


def shifted_or(out: np.ndarray, image: np.ndarray, dy: int) -> None:
    """``out |= image`` moved down by ``dy`` rows."""
    if dy == 0:
        out |= image
    elif abs(dy) < len(image):
        if dy > 0:
            out[dy:] |= image[:-dy]
        else:
            out[:dy] |= image[-dy:]


def disk_reach(image: np.ndarray, radii) -> list[np.ndarray]:
    """For each radius, the pixels no further than it from a true pixel.

    The same set as ``distance_transform_edt(~image) <= radius``: a distance on
    a grid is the square root of a whole number, and that root is what is
    compared here too.
    """
    longest = int(np.floor(max(radii))) + 1
    # How far along its own row each pixel is from a true one, up to the largest radius.
    kind, far = (np.uint8, 200) if longest <= 50 else (np.uint16, 60_000)
    base = np.where(image, kind(0), kind(far))
    along = base.copy()
    for step in range(1, min(longest, image.shape[1] - 1) + 1):
        moved = base + kind(step)
        np.minimum(along[:, step:], moved[:, :-step], out=along[:, step:])
        np.minimum(along[:, :-step], moved[:, step:], out=along[:, :-step])
    answers = []
    for radius in radii:
        out = np.zeros(image.shape, dtype=bool)
        rows: dict[int, list[int]] = {}
        for dy in range(longest + 1):
            reach = [dx for dx in range(longest + 1) if np.sqrt(float(dy * dy + dx * dx)) <= radius]
            if reach:
                rows.setdefault(max(reach), []).append(dy)
        for reach, steps in rows.items():
            wide = along <= reach
            for dy in steps:
                shifted_or(out, wide, dy)
                if dy:
                    shifted_or(out, wide, -dy)
        answers.append(out)
    return answers


def ring_pixels(pieces: Pieces, empty: np.ndarray, pixels: np.ndarray, inner: float, outer: float):
    """The empty pixels between two distances of every piece.

    Yields ``(pieces, counts, values)`` for a sheet of pieces at a time, values
    in image order inside each piece. ``empty`` and ``pixels`` are image stacks,
    of which a short run of frames is in memory at a time.
    """
    step = frames_read_together(pieces.shape)
    edges = np.searchsorted(pieces.frame, np.arange(0, len(pieces.labels) + step, step))
    for index, (start, stop) in enumerate(zip(edges[:-1], edges[1:])):
        if stop > start:
            first = index * step
            yield from _some_ring_pixels(pieces, np.arange(start, stop), first, _run_of(empty, first, step),
                                         _run_of(pixels, first, step), inner, outer)


def _run_of(stack, first, count) -> np.ndarray:
    """``stack[first:first + count]`` in memory, each thread filling its own frames."""
    if isinstance(stack, np.ndarray):
        return stack[first:first + count]
    stop = min(first + count, len(stack))
    start = np.asarray(stack[first])
    out = np.empty((stop - first, *start.shape), start.dtype)
    out[0] = start

    def fill(index):
        out[index - first] = stack[index]
    in_threads(fill, range(first + 1, stop))
    return out


def _some_ring_pixels(pieces, some, first, empty, pixels, inner, outer):
    """:func:`ring_pixels` of ``some`` pieces, whose images are held from frame ``first`` on."""
    pad = int(np.floor(outer)) + 1
    rows, cols = pieces.shape

    def work(sheet):
        sheet.place()
        image = sheet.image()
        sheet.clear()
        near, far = disk_reach(image, (inner, outer))
        far &= ~near
        tile, y, x = sheet.field(np.flatnonzero(far))
        inside = (y >= 0) & (y < rows) & (x >= 0) & (x < cols)
        if not inside.all():
            tile, y, x = tile[inside], y[inside], x[inside]
        frame = pieces.frame[sheet.chosen][tile] - first
        keep = empty[frame, y, x]
        tile = tile[keep]
        values = pixels[frame[keep], y[keep], x[keep]].astype(np.float64)
        return sheet.chosen, np.bincount(tile, minlength=len(sheet.chosen)), values
    return in_threads(work, pieces.sheets(pad, some))


def pixels_within(pieces: Pieces, margin: float) -> np.ndarray:
    """How many pixels of the image lie within ``margin`` of each piece, itself included."""
    out = np.empty(pieces.size, dtype=np.int64)
    rows, cols = pieces.shape

    def count(sheet):
        sheet.place()
        image = sheet.image()
        sheet.clear()
        tile, y, x = sheet.field(np.flatnonzero(disk_reach(image, (margin,))[0]))
        inside = (y >= 0) & (y < rows) & (x >= 0) & (x < cols)
        out[sheet.chosen] = np.bincount(tile[inside], minlength=len(sheet.chosen))
    in_threads(count, pieces.sheets(int(np.floor(margin)) + 1))
    return out


# ------------------------------------------------------------------- sums
def exact_limit(values: np.ndarray, start: np.ndarray) -> np.ndarray:
    """Per piece, the total below which a sum of its values never rounds.

    A 32-bit float is a whole multiple of a step set by its size. When every
    value of a piece is one, any sum of them, of their differences, or of them
    times whole numbers is exact in 64 bits, whatever the order, until it
    reaches 2**53 of the smallest step. Zero means no such promise.
    """
    if not len(start):
        return np.empty(0)
    magnitude = np.abs(values)
    with np.errstate(over="ignore", invalid="ignore"):
        single = values.astype(np.float32).astype(np.float64) == values
        whole = np.rint(values) == values
    smallest = np.minimum.reduceat(np.where(magnitude > 0, magnitude, np.inf), start)
    largest = np.maximum.reduceat(magnitude, start)
    smallest = np.where(np.isfinite(smallest), smallest, 1.0)
    step = np.exp2(np.maximum(np.floor(np.log2(smallest)) - 23, -149))
    step = np.where(np.logical_and.reduceat(whole, start), np.maximum(step, 1.0), step)
    promised = np.logical_and.reduceat(single, start) & np.isfinite(largest)
    return np.where(promised, step * (0.99 * 2.0 ** 53), 0.0)


#: ``sum()`` of floats carries a correction term from Python 3.12.
_CORRECTED_SUM = sys.version_info >= (3, 12)


class python_sum:
    """Python's own ``sum()`` over many short lists at once, added item by item."""

    def __init__(self, first: np.ndarray):
        self.total = np.asarray(first, dtype=float).copy()
        self.correction = np.zeros(len(self.total))

    def add(self, index: np.ndarray, value: np.ndarray) -> None:
        old = self.total[index]
        new = old + value
        if _CORRECTED_SUM:
            self.correction[index] += np.where(np.abs(old) >= np.abs(value),
                                               (old - new) + value, (value - new) + old)
        self.total[index] = new

    def result(self) -> np.ndarray:
        return self.total + self.correction if _CORRECTED_SUM else self.total


# ------------------------------------------------------------- connections
def linked_components(count: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Which connected group each of ``count`` points is in, given its links."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not count:
        return np.empty(0, dtype=np.int32)
    return connected_components(coo_matrix((np.ones(len(a), dtype=np.int8), (a, b)), shape=(count, count)),
                                directed=False)[1]


def links_between(at: np.ndarray, width: int, cells: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of listed sheet positions that touch, sides and corners, each once."""
    number = np.full(cells + width + 1, -1, dtype=np.int32)
    number[at] = np.arange(len(at), dtype=np.int32)
    left, right = [], []
    for step in (1, width - 1, width, width + 1):
        other = number[at + step]
        hit = np.flatnonzero(other >= 0)
        left.append(hit)
        right.append(other[hit])
    return np.concatenate(left), np.concatenate(right)


class Skeletons:
    """The thinned one-pixel-wide figure of every piece, and which of its pixels touch."""

    def __init__(self, pieces: Pieces):
        from skimage.morphology import skeletonize

        def thin(sheet):
            sheet.place()
            kept = skeletonize(sheet.image()).reshape(-1)[sheet.at]
            at = sheet.at[kept]
            a, b = links_between(at, sheet.width, sheet.rows * sheet.width)
            found = sheet.pixel[kept], sheet.owner[kept], sheet.chosen, a, b
            sheet.clear()
            return found

        parts = in_threads(thin, pieces.sheets(1))
        pixel, piece, a, b, base = [], [], [], [], 0
        for kept, owner, chosen, first, second in parts:
            pixel.append(kept)
            piece.append(chosen[owner])
            a.append(first + base)
            b.append(second + base)
            base += len(kept)
        none = np.empty(0, dtype=np.int64)
        pixel = np.concatenate(pixel) if pixel else none
        piece = np.concatenate(piece) if piece else none
        a, b = (np.concatenate(v) if v else none for v in (a, b))
        # Back into piece order, which is also image order inside a piece.
        order = np.argsort(pixel, kind="stable")
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        a, b = rank[a], rank[b]
        #: Positions in the pieces' pixel lists, and the piece each belongs to.
        self.pixel, self.piece = pixel[order], piece[order]
        #: Every touching pair once, the earlier pixel first.
        self.a, self.b = np.minimum(a, b), np.maximum(a, b)
        self.count = np.bincount(self.piece, minlength=pieces.size)
        self.degree = np.bincount(self.a, minlength=len(pixel)) + np.bincount(self.b, minlength=len(pixel))
        for array in vars(self).values():
            _fixed(array)


# ------------------------------------------------------------ nearest cell
def nearest_cell_sizes(pieces: "Pieces") -> np.ndarray:
    """How many pixels of its frame lie closer to each piece than to any other."""
    from scipy.ndimage import distance_transform_edt

    out = np.zeros(pieces.size, dtype=np.int64)
    edges = np.searchsorted(pieces.frame, np.arange(len(pieces.labels) + 1))

    def count(index):
        a, b = edges[index], edges[index + 1]
        if b > a:
            image = np.asarray(pieces.labels[index])
            where = distance_transform_edt(image == 0, return_distances=False, return_indices=True)
            owner = image[where[0], where[1]].reshape(-1).astype(np.int64)
            out[a:b] = np.bincount(owner, minlength=int(pieces.label[b - 1]) + 1)[pieces.label[a:b]]
    in_threads(count, range(len(pieces.labels)), threads=min(16, os.cpu_count() or 1))
    return out


def nearest_other_cell(pieces: "Pieces") -> np.ndarray:
    """Distance from each piece to the closest pixel of any other in its frame.

    Infinite for a piece alone in its frame. The closest pixel of a piece always
    has a side neighbour outside it, so only those edge pixels are compared,
    and only between pieces whose boxes come near enough to matter.
    """
    out = np.full(pieces.size, np.inf)
    edges = np.searchsorted(pieces.frame, np.arange(len(pieces.labels) + 1))

    def gaps(first, second, y, x, start, count):
        best = np.empty(len(first), dtype=np.int64)
        for part in blocks(count[first] * count[second], 4_000_000):
            a, b = first[part], second[part]
            left = ragged(start[a], count[a])
            each = np.repeat(count[b], count[a])
            right = ragged(np.repeat(start[b], count[a]), each)
            left = np.repeat(left, each)
            apart = (y[left] - y[right]) ** 2 + (x[left] - x[right]) ** 2
            size = count[a] * count[b]
            best[part] = np.minimum.reduceat(apart, np.cumsum(size) - size)
        return best

    def work(index):
        a, b = edges[index], edges[index + 1]
        n = b - a
        if n < 2:
            return
        framed = np.pad(np.asarray(pieces.labels[index]), 1)
        middle = framed[1:-1, 1:-1]
        edge = ((framed[:-2, 1:-1] != middle) | (framed[2:, 1:-1] != middle)
                | (framed[1:-1, :-2] != middle) | (framed[1:-1, 2:] != middle))
        low, high = pieces.start[a], pieces.start[b - 1] + pieces.count[b - 1]
        y, x = pieces.y[low:high].astype(np.int64), pieces.x[low:high].astype(np.int64)
        kept = edge[y, x]
        owner = np.repeat(np.arange(n), pieces.count[a:b])[kept]
        y, x = y[kept], x[kept]
        count = np.bincount(owner, minlength=n)
        start = np.cumsum(count) - count
        box = np.zeros((n, n), dtype=np.int64)
        for lowest, highest in ((pieces.y0, pieces.y1 - 1), (pieces.x0, pieces.x1 - 1)):
            gap = lowest[a:b][:, None] - highest[a:b][None, :]
            box += np.maximum(np.maximum(gap, gap.T), 0) ** 2
        np.fill_diagonal(box, np.iinfo(np.int64).max)
        every = np.arange(n)
        closest = box.argmin(axis=1)
        best = gaps(every, closest, y, x, start, count)
        box[every, closest] = np.iinfo(np.int64).max
        first, second = np.nonzero(box < best[:, None])
        if len(first):
            np.minimum.at(best, first, gaps(first, second, y, x, start, count))
        out[a:b] = np.sqrt(best.astype(np.float64))
    in_threads(work, range(len(pieces.labels)))
    return out


# ----------------------------------------------------------- one per movie
@contextmanager
def shared(context):
    """Let every module of one run reuse one set of pieces for its labels."""
    if "_pieces" in context.__dict__:
        yield
        return
    context.__dict__["_pieces"] = None
    try:
        with held_open(context.labels, context.raw):
            yield
    finally:
        context.__dict__.pop("_pieces", None)


def pieces_of(context) -> Pieces:
    """The pieces of ``context.labels``; kept only inside :func:`shared`."""
    held = context.__dict__.get("_pieces", False)
    if held:
        return held
    made = Pieces(context.labels)
    if held is None:
        context.__dict__["_pieces"] = made
    return made
