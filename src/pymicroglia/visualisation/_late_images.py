"""Pictures on a figure that are worked out only while they are being drawn."""
from __future__ import annotations

import numpy as np
from matplotlib.image import AxesImage


class LateImage(AxesImage):
    """An image whose pixels come from ``make()`` each time they are needed."""

    def _pixels(self):
        return self._normalize_image_array(np.asarray(self._make()))

    def get_array(self):
        return self._pixels()

    def make_image(self, renderer, magnification=1.0, unsampled=False):
        small, self._A = self._A, self._pixels()
        try:
            return super().make_image(renderer, magnification, unsampled)
        finally:
            self._A = small


def late_image(ax, make, *, extent, **options):
    """``ax.imshow(make(), extent=extent, ...)`` for a colour image, without keeping the pixels."""
    image = ax.imshow(np.zeros((1, 1, 4)), extent=extent, **options)
    image.__class__, image._make = LateImage, make
    return image
