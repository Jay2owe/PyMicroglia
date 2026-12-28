"""Identity boundary geometry used by tracked-cell displays."""
from __future__ import annotations

import numpy as np

from .measure.pieces import in_threads


def outer_boundaries(labels: np.ndarray, width_px: int = 1) -> np.ndarray:
    """Identity-valued pixels immediately outside each labelled cell."""
    values = np.asarray(labels)
    if values.ndim not in (2, 3):
        raise ValueError(f"tracked outlines need 2D or 3D labels; got {values.shape}")
    width = int(width_px)
    if (isinstance(width_px, bool) or width < 1
            or float(width_px) != float(width)):
        raise ValueError("outline_width_px must be a whole number of at least 1")
    planes = values[None] if values.ndim == 2 else values
    boundaries = np.zeros(planes.shape, values.dtype)
    nothing = values.dtype.type(0)

    def draw(index):
        # Every pixel takes the highest identity other than its own within
        # ``width`` side steps. The accepted renderer loops identities in order,
        # so a later identity wins where two outside boundaries meet.
        frame = np.asarray(planes[index])
        frame = np.where(frame > 0, frame, nothing)
        out = boundaries[index]
        height, across = frame.shape
        for dy in range(-min(width, height - 1), min(width, height - 1) + 1):
            left = min(width - abs(dy), across - 1)
            to_y, from_y = slice(max(dy, 0), height + min(dy, 0)), slice(max(-dy, 0), height + min(-dy, 0))
            for dx in range(-left, left + 1):
                if not dy and not dx:
                    continue
                to = (to_y, slice(max(dx, 0), across + min(dx, 0)))
                near = frame[from_y, max(-dx, 0):across + min(-dx, 0)]
                np.maximum(out[to], np.where(near != frame[to], near, nothing), out=out[to])

    in_threads(draw, range(len(planes)))
    return boundaries[0] if values.ndim == 2 else boundaries
