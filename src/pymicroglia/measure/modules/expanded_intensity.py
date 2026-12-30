"""The default light: exclusive expanded outlines using the existing measurement arithmetic."""
from __future__ import annotations
import numpy as np
import pandas as pd
from ..._frame_reader import MadeStack
from ..declare import Column, Output, measurement
from ..expanded_outlines import analyse, expand_frame
from ..pieces import Pieces, pieces_of, pixels_within, ring_pixels
from ..signal import add_light_measures
import inspect

METHOD_VERSION = '2026-12-23-expanded-intensity-default-light-v2'
DEFAULTS = {name: inspect.signature(analyse).parameters[name].default for name in (
    'margin_px', 'background_inner_px', 'background_outer_px', 'min_background_px', 'background_statistic')}
PRODUCES = tuple(Column(key, label, unit, 'reporter') for key, label, unit in (
    ('original_integrated_density', 'Original-outline total', 'camera units'),
    ('expanded_integrated_density', 'Expanded-outline total', 'camera units'),
    ('corrected_expanded_integrated_density', 'Expanded total, background corrected', 'camera units'),
    ('corrected_expanded_integrated_density_mean3', 'Expanded total, background corrected, 3-frame mean', 'camera units'),
    ('expanded_area_px', 'Expanded outline area', 'px'),
    ('expanded_background_per_pixel', 'Expanded-outline local background', 'camera units'),
    ('expanded_background_px', 'Expanded-outline background pixels', 'px'),
    ('expansion_clipped_px', 'Expansion prevented by other cells or obstacles', 'px')))


@measurement(name='expanded_intensity', description='Total light in the outline grown by 3 px, with its local-background readout',
             requires=('labels', 'raw'), defaults=DEFAULTS, produces=PRODUCES,
             writes=(Output('expanded_intensity', grain=('identity', 'frame_index'), fold=True),))
def measure(context):
    options = {**DEFAULTS, **context.module_params('expanded_intensity')}
    margin, inner, outer = (float(options[k]) for k in ('margin_px', 'background_inner_px', 'background_outer_px'))
    if options['background_statistic'] not in {'mean', 'median'}:
        raise ValueError('background_statistic must be mean or median')
    if not (np.isfinite(inner) and np.isfinite(outer) and 0 <= inner < outer):
        raise ValueError('background radii require 0 <= inner < outer')
    minimum = options['min_background_px']
    if isinstance(minimum, bool) or int(minimum) != minimum or minimum < 1:
        raise ValueError('min_background_px must be a positive integer')
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('margin_px must be finite and nonnegative')

    pieces = pieces_of(context)
    columns = ['identity', 'frame_index', *[c.name for c in PRODUCES if not c.name.endswith('_mean3')]]
    if not pieces.size:
        return {'expanded_intensity': add_light_measures(pd.DataFrame([], columns=columns))}
    field = context.labels.shape[1:]
    # One bit per pixel: which are empty is asked again when the rings are read.
    empty = np.empty((context.n_frames, (field[0] * field[1] + 7) // 8), dtype=np.uint8)

    def enlarge(frame):
        blocked = ~context.valid_frame(frame)
        if context.unclaimed is not None:
            blocked |= context.unclaimed[frame] > 0
        grown = expand_frame(context.labels[frame], margin, blocked)
        empty[frame] = np.packbits((grown == 0) & ~blocked & np.isfinite(context.raw[frame]))
        return grown

    # Every original pixel is kept, so the enlarged cells are the same cells in
    # the same order.
    bigger = Pieces(MadeStack(context.labels.shape, enlarge))
    free = MadeStack(context.labels.shape, lambda frame: np.unpackbits(
        empty[frame], count=field[0] * field[1]).reshape(field).view(bool))
    background = np.full(pieces.size, np.nan)
    background_px = np.zeros(pieces.size, dtype=np.int64)
    average = getattr(np, options['background_statistic'])
    for chosen, sizes, ring in ring_pixels(bigger, free, context.raw, inner, outer):
        background_px[chosen] = sizes
        ends = np.cumsum(sizes)
        enough = sizes >= minimum
        for index, low, high in zip(chosen[enough].tolist(), (ends - sizes)[enough].tolist(), ends[enough].tolist()):
            background[index] = average(ring[low:high])
    with np.errstate(invalid='ignore', over='ignore'):
        original, total = pieces.totals(context.raw), bigger.totals(context.raw)
        rows = pd.DataFrame(dict(
            identity=pieces.label, frame_index=pieces.frame,
            original_integrated_density=original, expanded_integrated_density=total,
            corrected_expanded_integrated_density=total - background * bigger.count,
            expanded_area_px=bigger.count, expanded_background_per_pixel=background,
            expanded_background_px=background_px,
            expansion_clipped_px=pixels_within(pieces, margin) - bigger.count), columns=columns)
    return {'expanded_intensity': add_light_measures(rows)}

