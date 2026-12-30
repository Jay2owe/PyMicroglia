"""Original within-mask intensity and area for every saved cell and native frame."""
import numpy as np
import pandas as pd
from .mask_io import paired, clock
from .pieces import Pieces, frames_at_once, identities_in
from .signal import (LIGHT_MEASURES, add_light_measures, bigger_outline_lights, cell_backgrounds, centered_frame_mean,
                     light_values)

METHOD_VERSION = "2026-09-28-native-cell-signal-v1"


def analyse(raw, labels, *, source_frame_offset=0, frame_interval_h=.5, background=False):
    """Return sums, areas and a three-frame mean; absent masks stay missing.

    Accept TIFF paths or arrays. The mean requires consecutive observed frames.
    Measurement pixels are read before any display mapping or filtering.
    ``background=True`` adds the background-removed light measures.
    """
    offset, cadence = clock(source_frame_offset, frame_interval_h)
    raw, labels = paired(raw, labels, offset)
    identities = identities_in(labels)
    count = len(raw)
    signal = np.full((len(identities), count), np.nan)
    area = np.full_like(signal, np.nan)
    glow = np.full_like(signal, np.nan)
    bigger = np.full((3, *signal.shape), np.nan)
    step = frames_at_once(labels.shape[1:])
    for low in range(0, len(labels), step):
        masks, images = np.asarray(labels[low:low + step]), np.asarray(raw[low + offset:low + offset + step])
        cells = Pieces(masks)
        if not cells.size:
            continue
        row, column = np.searchsorted(identities, cells.label), cells.frame + low + offset
        area[row, column] = cells.count
        signal[row, column] = cells.native_totals(images)
        if background:
            glow[row, column] = cell_backgrounds(masks, images, cells)
            bigger[:, row, column] = bigger_outline_lights(masks, images, cells)
    frames = np.arange(count)
    tables = []
    for identity, values, occupied, field, grown in zip(identities, signal, area, glow, bigger.swapaxes(0, 1)):
        tables.append(pd.DataFrame({"identity": identity, "source_frame_index": frames,
            "frame_index": frames - offset, "hours": frames * cadence,
            "mask_present": np.isfinite(occupied), "area_px": occupied,
            "integrated_density": values,
            "integrated_density_mean3": centered_frame_mean(values, frames, window=3),
            **({LIGHT_MEASURES[name].column: light_values(name, values, occupied, field)
                for name in ("total_as_drawn", "per_pixel")} if background else {}),
            **({LIGHT_MEASURES["total"].column: light_values("total", *grown)} if background else {})}))
    columns = ["identity", "source_frame_index", "frame_index", "hours", "mask_present",
               "area_px", "integrated_density", "integrated_density_mean3"]
    if not tables:
        return pd.DataFrame(columns=columns)
    table = pd.concat(tables, ignore_index=True)
    return add_light_measures(table, frame="source_frame_index") if background else table
