"""Default microglial reporter trace: original photons summed inside the mask."""

from __future__ import annotations

import numpy as np


DEFAULT_REPORTER_METRIC = "integrated_density_mean3"
DEFAULT_REPORTER_MEAN_FRAMES = 3


def centered_frame_mean(values: np.ndarray, frames: np.ndarray, *,
                        window: int = DEFAULT_REPORTER_MEAN_FRAMES
                        ) -> np.ndarray:
    """Mean full consecutive native-frame windows without bridging missing masks.

    Computed by Circadian Workbench's ``filter_trace`` (moving mean) on the
    frame-index clock: a frame keeps a value only when every frame of its
    centred window is present and consecutive, so the ends and the frames
    beside a gap stay missing.
    """
    source = np.asarray(values, dtype=float)
    indices = np.asarray(frames, dtype=int)
    if source.shape != indices.shape:
        raise ValueError("values and native frame indices must align")
    if isinstance(window, bool) or not isinstance(window, int) or window < 1 or window % 2 != 1:
        raise ValueError("window must be a positive odd frame count")
    if len(indices) > 1 and np.any(np.diff(indices) <= 0):
        raise ValueError("native frame indices must increase")
    if not len(source):
        return np.full(source.shape, np.nan, dtype=float)
    from .. import workbench

    return workbench.frame_window_mean(source, indices, window)
