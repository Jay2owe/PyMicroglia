"""Cells measured together give scikit-image's own numbers, bit for bit."""
import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize

from pymicroglia.measure.piece_shapes import region_shapes, skeleton_counts
from pymicroglia.measure.pieces import Pieces, disk_reach, nearest_other_cell


def movie(seed, frames=4, size=60):
    """Blobs, specks, thin arms, holes and cells in several parts, some on the border."""
    rng = np.random.default_rng(seed)
    labels = np.zeros((frames, size, size), np.uint16)
    grid = np.indices((size, size))
    for frame in range(frames):
        for cell in rng.permutation(np.arange(1, 12)):
            y, x = rng.integers(0, size, 2)
            blob = np.hypot(*(grid - np.array([y, x])[:, None, None])) <= rng.uniform(0, 8)
            for _ in range(rng.integers(0, 4)):
                blob[y, x:x + rng.integers(1, 18)] = True
                blob[y:y + rng.integers(1, 18), x] = True
            blob &= rng.random(blob.shape) > [0, .08, .4][seed % 3]
            labels[frame][blob] = cell * 5
    return labels


@pytest.mark.parametrize("seed", range(9))
def test_shapes_match_regionprops(seed):
    labels = movie(seed)
    pieces = Pieces(labels)
    shapes, counts = region_shapes(pieces), skeleton_counts(pieces)
    regions = [region for frame in labels for region in regionprops(frame)]
    assert [region.label for region in regions] == pieces.label.tolist()
    assert [region.area for region in regions] == pieces.count.tolist()
    for name, values in shapes.items():
        if name == "n_components":
            expected = [label(region.image, connectivity=2).max() for region in regions]
        else:
            with np.errstate(all="ignore"):
                expected = [getattr(region, name) for region in regions]
        assert np.array_equal(np.array(expected, float), np.asarray(values, float), equal_nan=True), name
    assert [int(skeletonize(np.pad(region.image, 1)).sum()) for region in regions] == counts["skeleton_px"].tolist()


@pytest.mark.parametrize("radius", (0, 1, 2.5, 4, 12))
def test_reach_is_the_exact_distance(radius):
    image = np.random.default_rng(1).random((50, 70)) < .01
    assert np.array_equal(disk_reach(image, (radius,))[0], ndi.distance_transform_edt(~image) <= radius)


@pytest.mark.parametrize("seed", range(4))
def test_nearest_other_cell(seed):
    labels = movie(seed)
    pieces = Pieces(labels)
    expected = []
    for frame, cell in zip(pieces.frame, pieces.label):
        others = (labels[frame] > 0) & (labels[frame] != cell)
        away = ndi.distance_transform_edt(~others) if others.any() else np.full(others.shape, np.inf)
        expected.append(away[labels[frame] == cell].min())
    assert np.array_equal(expected, nearest_other_cell(pieces))
    alone = Pieces(np.where(labels == labels.max(), labels, 0))
    assert np.isinf(nearest_other_cell(alone)).all()
