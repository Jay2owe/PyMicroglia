"""Rings are counted a run of cells at a time; the size of a run must not show in the result."""
import numpy as np
import pytest

from pymicroglia.measure.modules import sholl


@pytest.mark.parametrize("together", [1, 7, 50])
def test_any_run_length_gives_the_same_rings(monkeypatch, together):
    rng = np.random.default_rng(3)
    count = np.array([1, 12, 3, 60, 9, 2])
    distances = rng.uniform(0, 9, count.sum())
    width = rng.uniform(.4, 2, len(count))
    owner = np.repeat(np.arange(len(count)), count)
    ring = np.floor(distances / width[owner]).astype(int)
    expected = np.zeros((len(count), 5), int)
    np.add.at(expected, (owner[ring < 5], ring[ring < 5]), 1)

    monkeypatch.setattr(sholl, "PIXELS_TOGETHER", together)
    assert np.array_equal(sholl._occupied(distances, count, width, 5), expected)
    runs = list(sholl._runs(count))
    assert [i for some, _ in runs for i in range(some.start, some.stop)] == list(range(len(count)))
    assert [i for _, pixels in runs for i in range(pixels.start, pixels.stop)] == list(range(count.sum()))
