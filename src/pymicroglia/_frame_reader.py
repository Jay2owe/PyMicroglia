"""Image stacks read from their file one frame at a time, instead of all at once."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from numpy.lib.mixins import NDArrayOperatorsMixin


class _HeldOpen:
    """One open file for each thread that reads, until :meth:`close`."""

    def __init__(self, path):
        self._path, self._mine, self._files, self._lock = path, threading.local(), [], threading.Lock()

    def file(self):
        """This thread's open file, or nothing once closed."""
        if self._files is None:
            return None
        if not hasattr(self._mine, "file"):
            opened = open(self._path, "rb", buffering=0)
            with self._lock:
                self._files.append(opened)
            self._mine.file = opened
        return self._mine.file

    def close(self):
        files, self._files = self._files, None
        for file in files or ():
            file.close()


@contextmanager
def held_open(*stacks):
    """Keep the files of any stacks left on disk open while they are read many times."""
    held = [stack for stack in stacks if isinstance(stack, FileStack) and stack._held is None]
    for stack in held:
        stack._held = _HeldOpen(stack._path)
    try:
        yield
    finally:
        for stack in held:
            stack._held.close()
            stack._held = None


class FileStack(NDArrayOperatorsMixin):
    """A ``(frame, row, column)`` stack left on disk, used like the array it holds.

    Asking for a frame reads that frame. A run of frames is another stack left
    on disk. Anything else (arithmetic, comparisons, NumPy functions, reading
    across frames) works on the whole stack, loaded for that one use. Frames
    are read-only, because a change to one would not reach the next reader.
    """

    def __init__(self, path, dtype, shape, offset, frames=None):
        self._path, self._offset = path, int(offset)
        self._stored = np.dtype(dtype)
        self.dtype = self._stored.newbyteorder("=")
        self._plane = tuple(int(n) for n in shape[1:])
        self._frames = range(int(shape[0])) if frames is None else frames
        self._held = None

    ndim = 3

    @property
    def shape(self):
        return (len(self._frames), *self._plane)

    @property
    def size(self):
        return len(self._frames) * self._plane[0] * self._plane[1]

    @property
    def nbytes(self):
        return self.size * self.dtype.itemsize

    def __len__(self):
        return len(self._frames)

    def _read(self, first, count):
        """``count`` neighbouring frames of the file, as one array."""
        each = self._plane[0] * self._plane[1]
        start = self._offset + first * each * self._stored.itemsize
        file = self._held.file() if self._held is not None else None
        # One unbuffered read has a size limit, which a run of frames can pass.
        if file is None or count * each * self._stored.itemsize > 2 ** 30:
            values = np.fromfile(self._path, self._stored, count * each, offset=start)
        else:
            values = np.empty(count * each, self._stored)
            file.seek(start)
            values = values[:file.readinto(memoryview(values).cast("B")) // self._stored.itemsize]
        if values.size != count * each:
            raise ValueError(f"{self._path} is shorter than its header says")
        return values.astype(self.dtype, copy=False).reshape(count, *self._plane)

    def _frame(self, index):
        frame = self._read(index, 1)[0]
        frame.flags.writeable = False
        return frame

    def _window(self, index, rows, columns):
        """Some rows and columns of one frame, reading no further rows."""
        top, stop, step = rows.indices(self._plane[0])
        if step != 1 or stop <= top:
            return self._frame(index)[rows, columns]
        width = self._plane[1]
        values = np.fromfile(self._path, self._stored, (stop - top) * width,
                             offset=self._offset + (index * self._plane[0] + top) * width * self._stored.itemsize)
        if values.size != (stop - top) * width:
            raise ValueError(f"{self._path} is shorter than its header says")
        window = values.astype(self.dtype, copy=False).reshape(-1, width)[:, columns]
        window.flags.writeable = False
        return window

    def _windows(self, frames, rows, columns):
        """The same rows and columns of several frames, opening the file once."""
        top, stop, step = rows.indices(self._plane[0])
        if step != 1 or stop <= top:
            return np.stack([self._window(frame, rows, columns) for frame in frames])
        width = self._plane[1]
        band = np.empty((stop - top, width), self._stored)
        out = np.empty((len(frames), stop - top, len(range(*columns.indices(width)))), self.dtype)
        with open(self._path, "rb", buffering=0) as file:
            for place, frame in enumerate(frames):
                file.seek(self._offset + (frame * self._plane[0] + top) * width * self._stored.itemsize)
                if file.readinto(memoryview(band).cast("B")) != band.nbytes:
                    raise ValueError(f"{self._path} is shorter than its header says")
                out[place] = band[:, columns]
        return out

    def _points(self, frames, rows, columns):
        """``stack[frames, rows, columns]`` for one position in each, a frame at a time."""
        out = np.empty(len(frames), self.dtype)
        order = np.argsort(frames, kind="stable")
        named, first = np.unique(frames[order], return_index=True)
        for index, some in zip(named.tolist(), np.split(order, first[1:])):
            out[some] = self[index][rows[some], columns[some]]
        return out

    def __iter__(self):
        for frame in self._frames:
            yield self._frame(frame)

    def __getitem__(self, key):
        first, rest = (key[0], key[1:]) if isinstance(key, tuple) and key else (key, ())
        if isinstance(first, slice):
            part = FileStack(self._path, self._stored, self.shape, self._offset, self._frames[first])
            part._held = self._held
            return part if not rest else part._gather(range(len(part)), rest)
        if isinstance(first, (int, np.integer)) and not isinstance(first, (bool, np.bool_)):
            if len(rest) == 2 and all(isinstance(one, slice) for one in rest):
                return self._window(self._frames[int(first)], *rest)
            frame = self._frame(self._frames[int(first)])
            return frame[rest] if rest else frame
        if isinstance(first, (list, np.ndarray)):
            chosen = np.asarray(first)
            if chosen.ndim == 1 and chosen.dtype.kind in "iu":
                if not rest:
                    return self._gather(chosen.tolist(), ())
                if len(rest) == 2 and all(isinstance(one, np.ndarray) and one.shape == chosen.shape
                                          and one.dtype.kind in "iu" for one in rest):
                    return self._points(chosen, *rest)
                if len(rest) == 2 and all(isinstance(one, slice) for one in rest):
                    return self._gather(chosen.tolist(), rest)
        return np.asarray(self)[key]

    def _gather(self, indices, rest):
        """``stack[indices, *rest]``, holding one frame beside the answer."""
        if len(rest) == 2 and all(isinstance(one, slice) for one in rest) and len(indices):
            return self._windows([self._frames[index] for index in indices], *rest)
        out = None
        for place, index in enumerate(indices):
            part = self[index] if not rest else self[(index, *rest)]
            if out is None:
                out = np.empty((len(indices), *np.shape(part)), self.dtype)
            out[place] = part
        return np.asarray(self)[(indices, *rest)] if out is None else out

    def __getattr__(self, name):
        # Every other array attribute, from the whole stack.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(np.asarray(self), name)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError("a stack on disk cannot be used without copying it")
        frames = self._frames
        if frames.step == 1 or len(frames) < 2:
            values = self._read(frames.start, len(frames))
        else:
            values = np.empty(self.shape, self.dtype)
            for index, frame in enumerate(self):
                values[index] = frame
        return values if dtype is None else values.astype(dtype, copy=False)

    def __array_ufunc__(self, ufunc, method, *inputs, **options):
        return getattr(ufunc, method)(*(np.asarray(one) if isinstance(one, FileStack) else one for one in inputs),
                                      **options)

    def min(self):
        return min(frame.min() for frame in self)

    def max(self):
        return max(frame.max() for frame in self)

    def any(self):
        return np.bool_(any(frame.any() for frame in self))

    def copy(self):
        return np.asarray(self)

    def __repr__(self):
        return f"FileStack({self.shape}, {self.dtype}, {str(self._path)!r})"


class MadeStack:
    """A stack worked out a frame at a time by ``make(index)``, and never kept."""

    ndim = 3

    def __init__(self, shape, make):
        self.shape, self._make = tuple(shape), make

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self[key[0]][key[1:]]
        if isinstance(key, slice):
            from .measure.pieces import in_threads
            return np.stack(in_threads(self._make, range(*key.indices(len(self)))))
        return self._make(int(key))


def open_stack(path):
    """The stack in a TIFF, left on disk where its layout allows; otherwise ``tifffile.imread``."""
    import tifffile
    path = Path(path)
    try:
        with tifffile.TiffFile(path) as tif:
            series, whole = tif.series[0], len(tif.series) == 1
            offset, shape, dtype = series.dataoffset, series.shape, series.dtype
            order = tif.byteorder
    except (IndexError, tifffile.TiffFileError):
        return tifffile.imread(path)
    if not whole or offset is None or len(shape) != 3 or not np.prod(shape) or dtype.kind not in "iuf":
        return tifffile.imread(path)
    return FileStack(path.resolve(), dtype.newbyteorder(order), shape, offset)


def mean_frame(stack, less=None):
    """``stack.mean(axis=0)``, or ``(stack - less[:, None, None]).mean(axis=0)``, one frame at a time.

    For stacks of floats: NumPy adds whole frames in this order too, so the
    digits are the same.
    """
    total = None
    for index in range(len(stack)):
        frame = np.asarray(stack[index]) if less is None else stack[index] - less[index]
        if total is None:
            total = np.array(frame)
        else:
            total += frame
    return np.true_divide(total, np.intp(len(stack)), out=total, casting="unsafe")


def mean_of_pixels(stack, at, together=16):
    """``stack.reshape(len(stack), -1)[:, at].mean(axis=1)``, a few frames at a time."""
    edges = [*range(0, len(stack), together), len(stack)]
    if len(edges) > 2 and edges[-1] - edges[-2] == 1:
        # NumPy adds the pixels of a lone frame in another order.
        del edges[-2]
    return np.concatenate([np.asarray(stack[a:b]).reshape(b - a, -1)[:, at].mean(axis=1)
                           for a, b in zip(edges[:-1], edges[1:])])


def every_nth(stack, step):
    """``stack.reshape(-1)[::step]``, one frame at a time."""
    if not isinstance(stack, FileStack):
        return stack.reshape(-1)[::step]
    each, step = stack.shape[1] * stack.shape[2], int(step)
    # A slice would keep its whole frame in memory.
    return np.concatenate([frame.reshape(-1)[-(index * each) % step::step].copy()
                           for index, frame in enumerate(stack)])


def ever(stack, test):
    """``test(stack).any(axis=0)``: pixels where ``test`` held in at least one frame."""
    found = np.zeros(stack.shape[1:], bool)
    for frame in stack:
        found |= test(frame)
    return found
