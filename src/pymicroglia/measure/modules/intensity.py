"""Reporter signal inside each cell in each frame.

For this dataset the registered raw stack is the mCherry channel driven by the
CD68 promoter, so signal inside an outline is phagolysosomal reporter load.
The package makes no assumption about that: it measures whatever single-channel
signal the outlines were built from.

Every cell gets its own local background, taken from a ring of empty field just
outside it that belongs to no other cell. Comparing a cell to the field beside
it rather than to a single number for the whole image is what stops slow
illumination drift being read as biology.

The sum inside the mask with that local background taken off is
``total_as_drawn`` in ``measure/signal.py``. The default, ``total``, is the same
in an outline grown by 3 px and comes from ``expanded_intensity``, which runs
whenever this module does. Saved here beside it: ``total_size_removed``, ``total_with_background`` and ``per_pixel``.

Ported from Motion's ``analysis/modules/intensity.py`` on 2026-09-21 (stage 04 of the Motion port); the arithmetic is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymicroglia._frame_reader import MadeStack
from pymicroglia.measure.context import MeasurementContext
from pymicroglia.measure.declare import Column, Output, measurement
from pymicroglia.measure.pieces import Pieces, in_threads, pieces_of, ring_pixels
from pymicroglia.measure.signal import add_light_measures, ring_background

#: Bumped when this module's arithmetic changes; recorded in the run record.
METHOD_VERSION = "2026-12-23-intensity-light-measures-v3"

DEFAULTS = {
    "background_ring_inner_px": 4,
    "background_ring_outer_px": 12,
    "min_background_px": 25,
    "bright_threshold_multiplier": 2.0,
}


#: Everything here is in camera units, not calibrated intensity, and the
#: ``reporter`` role keeps all of it one colour family across the figure set.
PRODUCES = (
    Column("signal_mean", "Reporter signal", "camera units", "reporter"),
    Column("signal_median", "Reporter signal, median", "camera units", "reporter"),
    Column("signal_std", "Reporter signal, s.d.", "camera units", "reporter"),
    Column("signal_p10", "Reporter signal, 10th percentile", "camera units", "reporter"),
    Column("signal_p90", "Reporter signal, 90th percentile", "camera units", "reporter"),
    Column("signal_max", "Brightest pixel", "camera units", "reporter"),
    Column("integrated_density", "Reporter total", "camera units", "reporter"),
    Column("integrated_density_mean3", "Reporter total, 3-frame mean", "camera units", "reporter"),
    Column("background_median", "Local background", "camera units", "reporter"),
    Column("background_px", "Local background ring", "px", "reporter"),
    Column("background_is_zero", "Background read exactly zero", "0 or 1", "reporter"),
    Column("corrected_mean", "Reporter intensity", "camera units", "reporter"),
    Column("corrected_mean_mean3", "Reporter intensity, 3-frame mean", "camera units", "reporter"),
    Column("corrected_integrated_density", "Reporter total, background removed", "camera units", "reporter"),
    Column("corrected_integrated_density_mean3", "Reporter total, background removed, 3-frame mean", "camera units", "reporter"),
    Column("size_removed_integrated_density", "Reporter total, background and size removed", "camera units", "reporter"),
    Column("size_removed_integrated_density_mean3", "Reporter total, background and size removed, 3-frame mean", "camera units", "reporter"),
    Column("signal_to_background", "Signal over background", "ratio", "reporter"),
    Column("bright_fraction_over_background", "Bright fraction", "fraction", "reporter"),
    Column("punctate_fraction", "Punctate fraction", "fraction", "reporter"),
    Column("punctate_px", "Punctate pixels", "px", "reporter"),
    Column("punctateness", "Punctateness", "ratio", "reporter"),
    Column("signal_cv", "Signal variability", "CV", "reporter"),
    Column("dff", "dF/F", "fraction", "reporter"),
)


WRITES = (
    Output("intensity", grain=("identity", "frame_index"), fold=True),
)


def _backgrounds(context: MeasurementContext, pieces: Pieces, inner: int, outer: int,
                 minimum: int) -> tuple[np.ndarray, np.ndarray]:
    """:func:`~pymicroglia.measure.signal.ring_background` of every cell in its own window."""
    level, count = np.empty(pieces.size), np.empty(pieces.size, dtype=np.int64)

    def free(frame):
        empty = context.labels[frame] == 0
        return empty if context.unclaimed is None else empty & ~(context.unclaimed[frame] > 0)

    empty = MadeStack(context.labels.shape, free)
    done = np.zeros(pieces.size, dtype=bool)
    if inner >= 0 and outer >= 0:
        for chosen, sizes, ring in ring_pixels(pieces, empty, context.raw, inner, outer):
            ends = np.cumsum(sizes)
            enough = sizes >= max(minimum, 1)
            for index, low, high in zip(chosen[enough].tolist(), (ends - sizes)[enough].tolist(),
                                        ends[enough].tolist()):
                level[index] = np.median(ring[low:high])
            count[chosen], done[chosen] = sizes, enough
    pad = outer + 2
    for index in np.flatnonzero(~done):
        window = (pieces.frame[index],
                  slice(max(int(pieces.y0[index]) - pad, 0), int(pieces.y1[index]) + pad),
                  slice(max(int(pieces.x0[index]) - pad, 0), int(pieces.x1[index]) + pad))
        level[index], count[index] = ring_background(
            context.labels[window] == pieces.label[index], context.raw[window].astype(np.float64),
            ~empty[window], inner_px=inner, outer_px=outer, min_px=minimum)
    return level, count


@measurement(
    name="intensity",
    description="Reporter signal inside each outline with a local background ring",
    requires=("labels", "raw"),
    defaults=DEFAULTS,
    produces=PRODUCES,
    writes=WRITES,
)
def measure(context: MeasurementContext) -> dict[str, pd.DataFrame]:
    params = {**DEFAULTS, **context.module_params("intensity")}
    inner_radius = int(params["background_ring_inner_px"])
    outer_radius = int(params["background_ring_outer_px"])
    minimum = int(params["min_background_px"])
    multiplier = float(params["bright_threshold_multiplier"])
    pieces = pieces_of(context)
    if not pieces.size:
        # What an empty list of rows always did here: there is no table to sort.
        raise KeyError("identity")

    background, background_px = _backgrounds(context, pieces, inner_radius, outer_radius, minimum)
    values = pieces.values(context.raw)
    names = ("signal_mean", "signal_median", "signal_std", "signal_p10", "signal_p90", "signal_max",
             "integrated_density", "corrected_mean", "corrected_integrated_density",
             "bright_fraction_over_background", "punctate_fraction")
    found = {name: np.empty(pieces.size) for name in names}
    punctate_px = np.empty(pieces.size, dtype=np.int64)

    def one_size(group):
        n, some, table = group
        signal = values[table]
        level = background[some][:, None]
        corrected = signal - level
        found["signal_mean"][some] = signal.mean(axis=1)
        found["signal_std"][some] = signal.std(axis=1, ddof=0)
        found["integrated_density"][some] = signal.sum(axis=1)
        found["corrected_mean"][some] = corrected.mean(axis=1)
        found["corrected_integrated_density"][some] = corrected.sum(axis=1)
        middle = np.median(signal, axis=1)
        found["signal_median"][some] = middle
        found["signal_p10"][some], found["signal_p90"][some] = np.percentile(signal, [10, 90], axis=1)
        found["signal_max"][some] = signal.max(axis=1)
        found["bright_fraction_over_background"][some] = (signal > level * multiplier).mean(axis=1)
        punctate = signal > (middle * multiplier)[:, None]
        found["punctate_fraction"][some] = punctate.mean(axis=1)
        punctate_px[some] = punctate.sum(axis=1)

    in_threads(one_size, pieces.by_size())

    # Two different questions, and which one is answerable depends on the
    # input. If the stack has already been background-subtracted the field
    # outside the cells is exactly zero, so "brighter than the background" is
    # undefined and only the within-cell measure means anything. Both are
    # emitted; the flag says which to trust.
    background_is_zero = background <= 0
    mean, median = found["signal_mean"], found["signal_median"]
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = {
            "identity": pieces.label,
            "frame_index": pieces.frame,
            "outline_px": pieces.count,
            **{name: found[name] for name in ("signal_mean", "signal_median", "signal_std", "signal_p10",
                                              "signal_p90", "signal_max", "integrated_density")},
            "background_median": background,
            "background_px": background_px,
            "background_is_zero": background_is_zero,
            "corrected_mean": found["corrected_mean"],
            "corrected_integrated_density": found["corrected_integrated_density"],
            "signal_to_background": np.where(background_is_zero, np.nan, mean / background),
            "bright_fraction_over_background": np.where(
                background_is_zero, np.nan, found["bright_fraction_over_background"]),
            # How much of the cell is much brighter than the rest of the same
            # cell: a proxy for punctate reporter, which for CD68 is
            # phagolysosomal accumulation rather than diffuse expression.
            "punctate_fraction": found["punctate_fraction"],
            "punctate_px": punctate_px,
            "punctateness": np.where(median > 0, found["signal_p90"] / median, np.nan),
            "signal_cv": np.where(mean > 0, found["signal_std"] / mean, np.nan),
        }

    cell_frame = pd.DataFrame(rows).sort_values(["identity", "frame_index"]).reset_index(drop=True)
    cell_frame = add_light_measures(cell_frame, area=cell_frame.pop("outline_px"))

    # dF/F against each cell's own median, the standard way to compare cells
    # whose absolute brightness differs for reasons that are not biological.
    baseline = cell_frame.groupby("identity")["corrected_mean"].transform("median")
    cell_frame["dff"] = np.where(
        baseline.abs() > 0, (cell_frame["corrected_mean"] - baseline) / baseline, np.nan
    )
    return {"intensity": cell_frame}
