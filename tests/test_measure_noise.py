"""The bulk noise and lag arithmetic answers exactly as Workbench does one at a time."""

import numpy as np
import pytest

from pymicroglia import workbench
from pymicroglia.measure.modules.recurrence import _rates, recurrence_runs
from pymicroglia.measure.noise import correlations, coupling_copies, lagged_pairs, state_copies

SERIES = {
    "walk": np.cumsum(np.random.default_rng(1).normal(size=97)),
    "even": np.random.default_rng(2).gamma(2.0, size=64) * 1e4,
    "short": np.array([1.0, 2.5]),
    "flat": np.full(12, 3.7),
    "single": np.array([4.0]),
}


@pytest.mark.parametrize("kind", ["ar1", "phase_randomised"])
@pytest.mark.parametrize("name", SERIES)
def test_coupling_copies_are_workbench_draws(name, kind):
    values = SERIES[name]
    one = getattr(workbench.contact_statistics, kind)
    ours, theirs = np.random.default_rng(5), np.random.default_rng(5)
    expected = np.array([one(values, theirs) for _ in range(11)])
    np.testing.assert_array_equal(coupling_copies(values, kind, 11, ours), expected)
    assert ours.random() == theirs.random()


@pytest.mark.parametrize("model", ["ar1", "shuffle"])
def test_state_copies_are_workbench_draws(model):
    values = np.random.default_rng(3).normal(size=(71, 5)).cumsum(axis=0)
    for table in (values, np.where(np.arange(5) == 2, 0.0, values)):
        ours, theirs = np.random.default_rng([9, 4]), np.random.default_rng([9, 4])
        expected = np.stack([np.column_stack([
            workbench.surrogate(table[:, column], model, theirs) for column in range(5)])
            for _ in range(7)])
        np.testing.assert_array_equal(state_copies(table, model, 7, ours), expected)
        assert ours.random() == theirs.random()


def test_correlations_are_workbench_correlations():
    generator = np.random.default_rng(8)
    for size in (2, 3, 4, 31, 200, 481):
        left = generator.normal(size=size).cumsum()
        rights = generator.normal(size=(9, size)).cumsum(axis=1)
        rights[4] = 2.0
        for rows in (rights, np.where(generator.random(rights.shape) < 0.1, np.nan, rights)):
            expected = [workbench.contact_statistics.correlation(left, row) for row in rows]
            np.testing.assert_array_equal(correlations(left, rows), expected)
    assert np.isnan(correlations(np.ones(5), generator.normal(size=(2, 5)))).all()


def test_lagged_pairs_match_a_lookup_by_frame():
    frames = np.array([3, 4, 5, 9, 10, 10, 14])
    for lag, (rows, partners) in zip(range(-6, 7), lagged_pairs(frames, range(-6, 7))):
        by_frame = {int(frame): index for index, frame in enumerate(frames)}
        expected = [(index, by_frame[frame - lag]) for index, frame in enumerate(frames)
                    if frame - lag in by_frame]
        assert list(zip(rows.tolist(), partners.tolist())) == expected


def _runs_by_walking(matrix):
    values = matrix.copy()
    np.fill_diagonal(values, False)
    size, kept = len(values), [0, 0]
    for y, x in zip(*np.nonzero(values)):
        for which, (dy, dx) in enumerate(((1, 1), (1, 0))):
            kept[which] += any(0 <= y + s * dy < size and 0 <= x + s * dx < size
                               and values[y + s * dy, x + s * dx] for s in (-1, 1))
    total = values.sum()
    return (kept[0] / total, kept[1] / total) if total else (0.0, 0.0)


@pytest.mark.parametrize("density", [0.0, 0.1, 0.5, 1.0])
def test_recurrence_runs_and_rates(density):
    generator = np.random.default_rng(13)
    for size in (2, 5, 30):
        matrix = generator.random((size, size)) < density
        assert recurrence_runs(matrix) == _runs_by_walking(matrix)
        expected = [np.mean(np.diagonal(matrix, offset=lag)) for lag in range(1, size)]
        np.testing.assert_array_equal(_rates(matrix, size - 1), expected)
