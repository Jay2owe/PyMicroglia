"""Many matched-noise copies of one trace at once, and their correlations.

Circadian Workbench owns the noise models and the correlation. These are the
same draws, in the same order, and the same arithmetic, done for a whole block
of copies together; ``tests/test_measure_noise.py`` holds each to Workbench's
one-at-a-time version bit for bit.
"""

from __future__ import annotations

import numpy as np

from pymicroglia import workbench

_statistics = workbench.contact_statistics


def _carried(first: np.ndarray, noise: np.ndarray, phi: float) -> np.ndarray:
    """``out[i] = phi * out[i - 1] + noise[i]`` along each row."""
    out = np.empty((len(first), noise.shape[1] + 1))
    out[:, 0] = first
    for index in range(noise.shape[1]):
        out[:, index + 1] = phi * out[:, index] + noise[:, index]
    return out


def _constant(rows: np.ndarray) -> np.ndarray:
    """``np.allclose(row, row[0])`` for each finite row."""
    first = rows[:, :1]
    return (np.abs(rows - first) <= 1e-8 + 1e-5 * np.abs(first)).all(axis=1)


def coupling_copies(values: np.ndarray, kind: str, count: int,
                    generator: np.random.Generator) -> np.ndarray:
    """``count`` draws of Workbench's ``ar1`` or ``phase_randomised``, one per row."""
    values = np.asarray(values, dtype=float)
    size = len(values)
    centred = values - np.nanmean(values)
    if not count or not np.isfinite(centred).all():
        one = _statistics.ar1 if kind == "ar1" else _statistics.phase_randomised
        return np.array([one(values, generator) for _ in range(count)]).reshape(count, size)
    if kind != "ar1":
        spectrum = np.fft.rfft(centred)
        rows = np.repeat(spectrum[None], count, axis=0)
        if len(spectrum) > 2:
            phases = generator.uniform(0, 2 * np.pi, (count, len(spectrum) - 2))
            rows[:, 1:-1] = np.abs(spectrum[1:-1]) * np.exp(1j * phases)
        return np.fft.irfft(rows, n=size, axis=1) + np.nanmean(values)
    if size < 3 or np.allclose(centred, 0):
        return np.array([generator.permutation(values) for _ in range(count)])
    denominator = float(np.sum(centred[:-1] ** 2))
    phi = float(np.sum(centred[1:] * centred[:-1]) / denominator) if denominator else 0.0
    phi = float(np.clip(phi, -0.98, 0.98))
    sigma = float(np.nanstd(centred) * np.sqrt(max(1.0 - phi * phi, 1e-6)))
    draws = generator.standard_normal((count, size))
    out = _carried(draws[:, 0] * (np.nanstd(centred) or 1.0), draws[:, 1:] * sigma, phi)
    return out + np.nanmean(values)


def state_copies(values: np.ndarray, model: str, count: int,
                 generator: np.random.Generator) -> np.ndarray:
    """``count`` noise copies of a frames x measurements table.

    Copy by copy and column by column is the order the draws are taken in, so
    the stack is what calling Workbench's ``surrogate`` in that order returns.
    """
    size, columns = values.shape
    mean = np.array([values[:, column].mean() for column in range(columns)])
    centred = values - mean
    if (model != "ar1" or size < 3 or not np.isfinite(centred).all()
            or any(np.allclose(centred[:, column], 0) for column in range(columns))):
        return np.stack([np.column_stack([
            workbench.surrogate(values[:, column], model, generator)
            for column in range(columns)]) for _ in range(count)])
    phi, spread = np.empty(columns), np.empty(columns)
    for column in range(columns):
        one = centred[:, column].copy()
        denominator = float(np.sum(one[:-1] ** 2))
        phi[column] = (float(np.clip(float(np.sum(one[1:] * one[:-1]) / denominator), -0.98, 0.98))
                       if denominator > 0 else 0.0)
        spread[column] = np.std(one)
    sigma = np.array([float(s * np.sqrt(max(1.0 - float(p) ** 2, 1e-06)))
                      for s, p in zip(spread, phi)])
    draws = generator.standard_normal((count, columns, size))
    out = np.empty((count, size, columns))
    out[:, 0] = draws[:, :, 0] * spread
    for index in range(1, size):
        out[:, index] = phi * out[:, index - 1] + draws[:, :, index] * sigma
    return out + mean


def correlations(left: np.ndarray, rights: np.ndarray) -> np.ndarray:
    """Workbench's ``correlation`` of one series against each row of ``rights``."""
    count, size = rights.shape
    if size < 3 or not (np.isfinite(left).all() and np.isfinite(rights).all()):
        return np.array([_statistics.correlation(left, row) for row in rights], dtype=float)
    out = np.full(count, np.nan)
    if not count or np.allclose(left, left[0]):
        return out
    usable = np.flatnonzero(~_constant(rights))
    if not len(usable):
        return out
    pairs = np.empty((len(usable), 2, size))
    pairs[:, 0] = left - left.mean()
    chosen = rights[usable]
    pairs[:, 1] = chosen - chosen.mean(axis=1)[:, None]
    table = np.matmul(pairs, pairs.transpose(0, 2, 1))
    table *= np.true_divide(1, size - 1)
    spread_left, spread_right = np.sqrt(table[:, 0, 0]), np.sqrt(table[:, 1, 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        value = table[:, 0, 1] / spread_left / spread_right
    out[usable] = np.clip(value, -1, 1)
    return out


def lagged_pairs(frames: np.ndarray, lags) -> list[tuple[np.ndarray, np.ndarray]]:
    """Which rows pair up at each lag; a negative lag means the first series leads.

    A frame named twice answers with its last row, as a lookup by frame does.
    """
    frames = np.asarray(frames, dtype=np.int64)
    low = int(frames.min()) if len(frames) else 0
    where = np.full(int(frames.max()) - low + 1 if len(frames) else 0, -1, dtype=np.int64)
    np.maximum.at(where, frames - low, np.arange(len(frames)))
    pairs = []
    for lag in lags:
        partner = frames - lag - low
        inside = np.flatnonzero((partner >= 0) & (partner < len(where)))
        found = where[partner[inside]]
        pairs.append((inside[found >= 0], found[found >= 0]))
    return pairs
