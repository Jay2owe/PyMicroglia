"""Pixel histories worked out together equal the plain one-at-a-time rules."""
import numpy as np
import pytest

from pymicroglia.figure_tables import pixel_fates
from pymicroglia.measure.modules import territory


@pytest.mark.parametrize("dtype", (np.uint16, np.int32))
@pytest.mark.parametrize("seed", range(6))
def test_modal_owner(seed, dtype):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 5, (1 + seed * 2, 400)).astype(dtype) * rng.integers(0, 2, 400).astype(dtype)
    expected = []
    for column in labels.T:
        owners, counts = np.unique(column[column > 0], return_counts=True)
        expected.append(owners[np.argmax(counts)] if len(owners) else 0)
    assert pixel_fates._modal_owners(labels).tolist() == expected


def test_fates_ignore_ground_no_cell_reaches():
    labels = np.random.default_rng(3).integers(0, 4, (12, 9, 11)).astype(np.uint16)
    labels[:, 2:5] = 0
    windows = {"a": range(4), "b": range(4, 9), "c": range(9, 12)}
    kept = labels[:, (labels != 0).any(axis=0)][:, None, :]
    for chosen in (None, [2], [3, 1]):
        whole, table = pixel_fates.pixel_fate_states(labels, windows, identities=chosen)
        compact, again = pixel_fates.pixel_fate_states(kept, windows, identities=chosen)
        assert np.array_equal(whole, compact) and table.equals(again)
    numbers, frames = pixel_fates._frames_present(labels)
    assert numbers.tolist() == [1, 2, 3]
    assert frames.tolist() == [int((labels == n).any(axis=(1, 2)).sum()) for n in numbers]


@pytest.mark.parametrize("counter", ("processor", "table"))
@pytest.mark.parametrize("pixels", (1, 8, 63, 64, 65, 300))
def test_coverage_of_reordered_footprints(pixels, counter, monkeypatch):
    if counter == "table":
        monkeypatch.delattr(np, "bitwise_count", raising=False)
    rng = np.random.default_rng(pixels)
    footprints = rng.random((17, pixels)) < .2
    orders = np.argsort(rng.random((40, 17)), axis=1)
    expected = [[footprints[order[:step + 1]].any(axis=0).sum() for step in range(17)] for order in orders]
    assert territory._covered(footprints, orders).tolist() == expected


def test_order_test_matches_first_arrivals():
    """The null curve counts, for every shuffle, the pixels first reached by each frame."""
    rng = np.random.default_rng(5)
    stacks = {name: rng.random((23, 7, 9)) < share for name, share in (("a", .05), ("b", .2), ("c", .01))}
    stacks["a"][[0, 4, 22]] = False
    stacks["empty"] = np.zeros((23, 7, 9), bool)
    units, curves, summary = territory.coverage_order_permutation_test(stacks, shuffles=150, random_state=9)
    generator, null = np.random.default_rng(9), []
    for name in "abc":
        mask = stacks[name]
        active, union = np.flatnonzero(mask.any(axis=(1, 2))), mask.any(axis=0)
        slot = np.argsort(np.argsort(generator.random((150, len(active))), axis=1), axis=1)
        first = np.array([[active[slot[i][mask[active][:, y, x]].min()] for y, x in np.argwhere(union)] for i in range(150)])
        null.append([np.cumsum(np.bincount(row, minlength=23), dtype=float) / float(union.sum()) for row in first])
    null = np.array(null)
    assert units.unit.tolist() == ["a", "b", "c"] and summary["units"] == 3
    assert units.permutation_auc_lo.tolist() == [np.quantile(np.mean(some, axis=1), .025) for some in null]
    population = np.median(null, axis=0)
    one = curves[curves.unit == "a"]
    assert one.permutation_median.tolist() == np.median(population, axis=0).tolist()
    assert one.permutation_hi.tolist() == np.quantile(population, .975, axis=0).tolist()


@pytest.mark.parametrize("cells", (1, 4, 5))
def test_shuffled_population_curves(cells, monkeypatch):
    rng = np.random.default_rng(cells)
    stacks = {name: rng.random((23, 9, 40)) < .04 * (name + 1) for name in range(cells)}
    stacks[0][:3] = False
    monkeypatch.setattr(territory, "SHUFFLES_TOGETHER", 7)
    curves = territory.coverage_order_permutation_test(stacks, shuffles=100, random_state=4)[1]
    generator, nulls = np.random.default_rng(4), []
    for mask in stacks.values():
        active = np.flatnonzero(mask.any(axis=(1, 2)))
        orders = np.argsort(generator.random((100, active.size)), axis=1)
        null = np.zeros((100, 23))
        for row, order in zip(null, orders):
            shuffled = np.zeros_like(mask)
            shuffled[active] = mask[active[order]]
            row[:] = np.logical_or.accumulate(shuffled).sum(axis=(1, 2)) / mask.any(axis=0).sum()
        nulls.append(null)
    population = np.median(np.stack(nulls), axis=0)
    first = curves[curves.unit == 0]
    assert np.array_equal(first.permutation_median, np.median(population, axis=0))
    assert np.array_equal(first.permutation_lo, np.quantile(population, .025, axis=0))
    assert np.array_equal(first.permutation_hi, np.quantile(population, .975, axis=0))
