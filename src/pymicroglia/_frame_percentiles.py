"""Percentiles of a whole stack, exactly as ``np.percentile`` gives them, without holding the stack."""
from __future__ import annotations

import numpy as np

from .measure.pieces import in_threads

#: Frames looked at first, to learn roughly where each percentile lies.
FIRST_LOOK = 8
#: How far either side of that, in percentage points, values are kept.
MARGIN = 1.5


class SomeFrames:
    """A stack of which only the frames named beforehand can be read."""

    def __init__(self, count, frames):
        self._count, self._frames = int(count), frames

    def __len__(self):
        return self._count

    def __getitem__(self, index):
        return self._frames[int(index)]


def _between(low, high, part):
    """NumPy's own interpolation between two neighbouring values."""
    step = high - low
    return high - step * (1 - part) if part >= .5 else low + step * part


def frame_percentiles(make, count, percentiles, keep=()):
    """``np.percentile`` over ``make(0) .. make(count - 1)``, and the frames in ``keep``.

    Each frame is made once and dropped, apart from the first few. Only values
    near a percentile are kept, and those equal to either end of what counts as
    near, often the many zeros of a dark background, are only counted. If the
    first look was misleading and a percentile lies outside what was kept, the
    whole stack is held after all.
    """
    count, keep = int(count), {int(index) for index in keep}
    looked = np.unique(np.linspace(0, count - 1, min(FIRST_LOOK, count)).round().astype(int)).tolist()
    first = dict(zip(looked, in_threads(make, looked)))
    sample = np.concatenate([frame.ravel() for frame in first.values()])
    asked = [float(value) for value in percentiles]
    if np.isnan(sample).any():
        ranges = [(-np.inf, np.inf)] * len(asked)
    else:
        ranges = [(np.percentile(sample, q - MARGIN) if q > MARGIN else -np.inf,
                   np.percentile(sample, q + MARGIN) if q < 100 - MARGIN else np.inf) for q in asked]
    del sample

    def one(index):
        frame = first.pop(index, None)
        if frame is None:
            frame = make(index)
        values = frame.ravel()
        near = [values[(values > low) & (values < high)] for low, high in ranges]
        counts = [(int(np.count_nonzero(values < low)), int(np.count_nonzero(values == low)),
                   int(np.count_nonzero(values == high)) if high > low else 0) for low, high in ranges]
        return values.size, bool(np.isnan(values).any()), near, counts, frame if index in keep else None

    found = in_threads(one, range(count))
    kept = {index: row[4] for index, row in enumerate(found) if row[4] is not None}
    if any(row[1] for row in found):
        return [np.float64(np.nan)] * len(asked), kept
    total, answers = sum(row[0] for row in found), []
    for number, q in enumerate(asked):
        place = (total - 1) * (q / 100)
        under = int(np.floor(place))
        over, part = min(under + 1, total - 1), place - under
        near = np.concatenate([row[2][number] for row in found])
        start, lowest, highest = (sum(row[3][number][k] for row in found) for k in range(3))
        if not (start <= under and over < start + lowest + len(near) + highest):
            return list(np.percentile(np.stack(in_threads(make, range(count))), asked)), kept
        inside = [rank - start - lowest for rank in (under, over)]
        wanted = [rank for rank in inside if 0 <= rank < len(near)]
        if wanted:
            near.partition(wanted)
        low, high = (near.dtype.type(end) for end in ranges[number])
        answers.append(_between(*(low if rank < 0 else near[rank] if rank < len(near) else high for rank in inside), part))
    return answers, kept
