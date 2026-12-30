"""Each cell's box and footprint, found in one pass over the recording."""
import numpy as np

from pymicroglia.figure_tables.patches import _boxes, _occupancy


def test_boxes_hold_every_pixel_and_nothing_more():
    labels = np.zeros((5, 30, 40), np.uint16)
    labels[0, 3:6, 10:12] = 7
    labels[4, 8:9, 2:5] = 7
    labels[2, 0:4, 0:4] = 2
    boxes = _boxes(labels, [7, 2, 9])
    assert boxes == {7: (slice(3, 9), slice(2, 12)), 2: (slice(0, 4), slice(0, 4)), 9: (slice(0, 0), slice(0, 0))}
    for cell, held in _occupancy(labels, boxes).items():
        assert np.array_equal(held, (labels == cell)[(slice(None), *boxes[cell])])
        assert held.sum() == (labels == cell).sum()
