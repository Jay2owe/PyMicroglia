"""Traces measured together must equal each object measured alone, bit for bit."""
import numpy as np
import pytest

from pymicroglia import controls, tracing


def alone(frames, mask, ring):
    """One object at a time, converting every whole frame."""
    inside, around = np.flatnonzero(mask.ravel()), np.flatnonzero(ring.ravel())
    raw, local = [], []
    for plane in frames:
        flat = np.asarray(plane, np.float32).ravel()
        value = float(flat[inside].mean())
        raw.append(value)
        local.append(value if not len(around) else value - float(flat[around].mean()))
    return np.asarray(raw, float), np.asarray(local, float)


def scene(seed, dtype, frames=40, size=130):
    rng = np.random.default_rng(seed)
    movie = rng.gamma(3, 700, (frames, size, size)).astype(dtype)
    labels = np.zeros((size, size), int)
    for index in range(1, 6):
        y, x = rng.integers(0, size, 2)
        labels[max(0, y - 4):y + 5, max(0, x - 3):x + 6] = index
    return movie, labels


@pytest.mark.parametrize("dtype", [np.uint16, np.float32, np.float64, np.int32])
@pytest.mark.parametrize("held", [1, 5000, 16_000_000])
def test_objects_together_equal_objects_alone(monkeypatch, dtype, held):
    monkeypatch.setattr(tracing, "HELD_VALUES", held)
    movie, labels = scene(3, dtype)
    masks = [labels == index for index in np.unique(labels[labels > 0])]
    rings = [tracing.ring_of(mask, (labels > 0) & ~mask, labels.shape) for mask in masks]
    rings[0] = np.zeros_like(rings[0])
    together = tracing.traces_of(iter(movie), [(np.flatnonzero(m), np.flatnonzero(r))
                                               for m, r in zip(masks, rings)])
    for (raw, local), mask, ring in zip(together, masks, rings):
        expected = alone(movie, mask, ring)
        assert raw.tobytes() == expected[0].tobytes()
        assert local.tobytes() == expected[1].tobytes()
        single = tracing.trace_of(movie, mask, ring)
        assert single[1].tobytes() == expected[1].tobytes()


def test_the_movie_is_read_once_however_many_objects():
    movie, labels = scene(4, np.uint16)
    reads = []

    def frames():
        for plane in movie:
            reads.append(1)
            yield plane

    places = [(np.flatnonzero(labels == index), np.flatnonzero(labels == 0)[:50])
              for index in np.unique(labels[labels > 0])]
    tracing.traces_of(frames(), places)
    assert len(reads) == len(movie)


@pytest.mark.parametrize("area", [1, 30, 113, 400])
@pytest.mark.parametrize("neighbours", [False, True])
def test_decoy_rings_match_the_drawn_ring(area, neighbours):
    size = 130
    _, labels = scene(area, np.uint16, frames=1, size=size)
    present = labels > 0
    occupied = np.random.default_rng(area).random(present.shape) < .9 if neighbours else present
    free = controls.free_tissue(labels, np.ones_like(present))
    options = dict(count=60, avoid=present, edge_px=2, tries=8)
    masks = [mask for _, mask in controls.decoy_masks(
        area, free, present.shape, rng=np.random.default_rng(1), **options)]
    quick = controls._decoy_rings(controls._decoy_places(
        area, free, present.shape, rng=np.random.default_rng(1), **options), occupied, present.shape)
    slow = []
    for mask in masks:
        ring = tracing.ring_of(mask, occupied, present.shape)
        if ring.sum() >= tracing.RING_MIN:
            slow.append((np.flatnonzero(mask), np.flatnonzero(ring)))
    assert masks and len(quick) == len(slow)
    for one, other in zip(quick, slow):
        assert np.array_equal(one[0], other[0]) and np.array_equal(one[1], other[1])
