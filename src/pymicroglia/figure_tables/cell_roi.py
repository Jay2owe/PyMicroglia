"""Keep the cells inside or outside a region drawn by the user (an ROI)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DEFAULTS = {'file': None, 'keep': 'inside', 'min_share': .5, 'name': 'ROI'}


def roi_settings(value):
    """``cell_roi`` checked and completed. None keeps every cell.

    ``file`` is an ImageJ ``.roi``, a ``RoiSet.zip`` (every shape in it counts) or a
    one-frame TIFF whose pixels above zero are inside. A path alone keeps the
    cells inside it. ``name`` is what the figure calls the region.
    """
    if value is None:
        return None
    if isinstance(value, (str, Path)):
        value = {'file': value}
    if not isinstance(value, dict) or set(value) - set(DEFAULTS) or not value.get('file'):
        raise ValueError('cell_roi needs an ROI file, and takes ' + ', '.join(DEFAULTS))
    settings = {**DEFAULTS, **value, 'file': str(value['file'])}
    if settings['keep'] not in {'inside', 'outside'}:
        raise ValueError('cell_roi keep must be inside or outside')
    share = settings['min_share']
    if isinstance(share, bool) or not isinstance(share, (int, float)) or not 0 < share <= 1:
        raise ValueError('cell_roi min_share must be above 0 and at most 1')
    return settings


def roi_words(settings):
    return f"{settings['keep']} the {settings['name']}"


def _inside(file, x, y):
    path = Path(file)
    if not path.is_file():
        raise FileNotFoundError(f'cell_roi file not found: {path}')
    kind = path.suffix.lower()
    if kind in {'.roi', '.zip'}:
        from matplotlib.path import Path as Shape
        from ..roi import read_roi, read_roi_zip
        polygons = [read_roi(path)] if kind == '.roi' else read_roi_zip(path)
        if not polygons:
            raise ValueError(f'cell_roi file holds no shapes: {path}')
        spots = np.column_stack([x, y])
        return np.any([Shape(np.column_stack([shape.x, shape.y])).contains_points(spots) for shape in polygons], axis=0)
    if kind in {'.tif', '.tiff'}:
        import tifffile
        mask = np.squeeze(tifffile.imread(path)) > 0
        if mask.ndim != 2:
            raise ValueError('cell_roi file must be a single image, not a stack')
        row, column = np.rint(y).astype(int), np.rint(x).astype(int)
        if len(row) and (row.min() < 0 or column.min() < 0 or row.max() >= mask.shape[0] or column.max() >= mask.shape[1]):
            raise ValueError('Some cells lie beyond the cell_roi image; it must match the measured recording')
        return mask[row, column]
    raise ValueError('cell_roi file must be a .roi, .zip or .tif file')


def roi_share(frame, file):
    """The share of each cell's tracked frames with its centre inside the ROI."""
    missing = {'centroid_x', 'centroid_y'} - set(frame)
    if missing:
        raise ValueError('cell_roi needs centroid_x and centroid_y in cell_frame.csv')
    placed = frame[['identity', 'centroid_x', 'centroid_y']].dropna()
    inside = _inside(file, placed.centroid_x.to_numpy(float), placed.centroid_y.to_numpy(float))
    return pd.Series(inside, index=placed.index).groupby(placed.identity).mean()


def cells_in_roi(frame, identities, settings):
    """The chosen ``identities`` on the kept side, and every cell's share inside."""
    share = roi_share(frame, settings['file'])
    counts = share.reindex(identities).dropna()
    chosen = counts >= settings['min_share']
    if settings['keep'] == 'outside':
        chosen = ~chosen
    kept = [int(one) for one in counts.index[chosen]]
    if not kept:
        raise ValueError(f'No measured cell is {roi_words(settings)}')
    return kept, share
