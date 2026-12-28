"""How a cell's light is measured: five named measures and their three-frame means.

``LIGHT_MEASURES`` is the one list of choices. Any setting that takes a
measurement column also takes one of these names, so ``metrics=["per_pixel"]``
works wherever ``metrics=["corrected_mean_mean3"]`` does.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np


class LightMeasure(NamedTuple):
    label: str
    column: str
    meaning: str

    @property
    def mean3(self) -> str:
        """The column a rhythm test and a figure read: the three-frame mean."""
        return self.column + "_mean3"


LIGHT_MEASURES: dict[str, LightMeasure] = {
    "total": LightMeasure(
        "Total light, bigger outline, background removed", "corrected_expanded_integrated_density",
        "All light inside the outline grown by 3 pixels, after taking off the field's glow beside "
        "the cell. Growing the outline catches light at the cell's edge."),
    "total_as_drawn": LightMeasure(
        "Total light, background removed", "corrected_integrated_density",
        "As total, inside the outline exactly as drawn."),
    "total_size_removed": LightMeasure(
        "Total light, background and outline size removed", "size_removed_integrated_density",
        "As total_as_drawn, then the part that rises and falls with outline size is taken off. "
        "A rhythm in light that travels with a rhythm in size is taken off too."),
    "total_with_background": LightMeasure(
        "Total light, background left in", "integrated_density",
        "All light inside the outline as drawn, field glow included. A daily change of outline size "
        "adds a daily change of glow."),
    "per_pixel": LightMeasure(
        "Light per pixel, background removed", "corrected_mean",
        "total_as_drawn divided by outline size. A daily change of size "
        "shows up as a daily change of this measure."),
}
DEFAULT_LIGHT_MEASURE = "total"
DEFAULT_REPORTER_METRIC = LIGHT_MEASURES[DEFAULT_LIGHT_MEASURE].mean3
DEFAULT_REPORTER_MEAN_FRAMES = 3


def light_column(name: str, *, averaged: bool = True) -> str:
    """The saved column behind a light-measure name; any other name is returned unchanged.

    ``averaged=False`` gives the single-frame column, for a caller that takes
    its own frame mean.
    """
    if name not in LIGHT_MEASURES:
        return name
    return LIGHT_MEASURES[name].mean3 if averaged else LIGHT_MEASURES[name].column


def resolve_light_names(value: Any, *, averaged: bool = True) -> Any:
    """``value`` with light-measure names turned into columns, in lists and ``a:b`` pairs too."""
    if isinstance(value, str):
        return ":".join(light_column(one, averaged=averaged) for one in value.split(":"))
    if isinstance(value, (list, tuple)):
        return type(value)(resolve_light_names(one, averaged=averaged) for one in value)
    return value


def resolve_light_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Every setting that names a measurement, with light-measure names turned into columns."""
    own_mean = (settings.get("preprocessing") or {}).get("mean_frames", 1) > 1
    return {key: resolve_light_names(value, averaged=not own_mean) if "metric" in key else value
            for key, value in settings.items()}


def measurement_names(settings: dict[str, Any]) -> set[str]:
    """Every measurement column named by a figure's settings."""
    found: set[str] = set()
    pending = [value for key, value in settings.items() if "metric" in key]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            found.update(value.split(":"))
        elif isinstance(value, (list, tuple)):
            pending.extend(value)
    return found


def available_light(value: Any, columns) -> Any:
    """``value`` with the default light swapped for the outline as drawn where a run lacks it.

    Runs measured before 2026-12-23 hold no bigger-outline light, and it cannot be
    worked out without the images. For defaults only: a column someone asked for by
    name must stay missing.
    """
    default, drawn = LIGHT_MEASURES[DEFAULT_LIGHT_MEASURE], LIGHT_MEASURES["total_as_drawn"]
    if default.column in columns or drawn.column not in columns:
        return value
    swap = {default.column: drawn.column, default.mean3: drawn.mean3}
    if isinstance(value, str):
        return ":".join(swap.get(one, one) for one in value.split(":"))
    if isinstance(value, (list, tuple)):
        return type(value)(available_light(one, columns) for one in value)
    return value


def light_measure(name: str) -> LightMeasure:
    if name not in LIGHT_MEASURES:
        raise ValueError(f"unknown light measure {name!r}; choose " + ", ".join(LIGHT_MEASURES))
    return LIGHT_MEASURES[name]


def frame_column(metric: str, columns) -> str:
    """The single-frame column behind a three-frame mean, when the table holds it."""
    source = metric.removesuffix("_mean3")
    return source if source in columns else metric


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


def ring_background(mask, pixels, occupied, *, inner_px: int = 4, outer_px: int = 12,
                    min_px: int = 25) -> tuple[float, int]:
    """Median of the empty ring round one cell, and how many pixels it holds.

    ``occupied`` marks every cell's pixels. A ring with fewer than ``min_px``
    empty pixels falls back to all empty pixels of the window given.
    """
    from scipy import ndimage as ndi

    if inner_px >= 0 and outer_px >= 0:
        # One exact distance map gives the same pixels as dilating by each disk.
        distance = ndi.distance_transform_edt(~mask)
        near, far = distance <= inner_px, distance <= outer_px
    else:
        from skimage.morphology import disk
        near = ndi.binary_dilation(mask, structure=disk(inner_px))
        far = ndi.binary_dilation(mask, structure=disk(outer_px))
    ring = pixels[far & ~near & ~occupied]
    if ring.size >= min_px:
        return float(np.median(ring)), int(ring.size)
    empty = ~occupied
    return (float(np.median(pixels[empty])) if empty.any() else 0.0), int(empty.sum())


def cell_background(labels, pixels, identity: int, *, outer_px: int = 12, **ring) -> float:
    """:func:`ring_background` for one identity of a whole labelled frame."""
    yy, xx = np.nonzero(labels == identity)
    pad = outer_px + 2
    window = (slice(max(int(yy.min()) - pad, 0), int(yy.max()) + pad + 1),
              slice(max(int(xx.min()) - pad, 0), int(xx.max()) + pad + 1))
    near = labels[window]
    return ring_background(near == identity, np.asarray(pixels[window], float), near > 0,
                           outer_px=outer_px, **ring)[0]


def bigger_outline_light(labels, pixels, identity: int, window=None) -> tuple[float, float, float]:
    """Summed light, size and background per pixel of one cell's outline grown by 3 pixels."""
    from .expanded_channels import analyse_frame

    row = analyse_frame(pixels, labels, int(identity), _window=window)[0]
    return row["expanded_integrated_density"], row["expanded_area_px"], row["background_per_pixel"]


def bigger_outline_lights(labels, images, cells) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """:func:`bigger_outline_light` for every cell of a stack, as three columns.

    ``cells`` is the :class:`~.pieces.Pieces` of ``labels``.
    """
    from .expanded_outlines import analyse, expand_frames, grown_light
    from .pieces import Pieces
    import inspect

    if not cells.size:
        return (np.empty(0),) * 3
    margin = inspect.signature(analyse).parameters["margin_px"].default
    light = grown_light(images, Pieces(expand_frames(labels, margin, None, np.empty_like(labels))))
    return light["expanded_integrated_density"], light["expanded_area_px"], light["background_per_pixel"]


def cell_backgrounds(labels, images, cells) -> np.ndarray:
    """:func:`cell_background` for every cell of a stack. ``cells`` as above."""
    from .pieces import ring_pixels
    import inspect

    options = inspect.signature(ring_background).parameters
    inner, outer, least = (options[name].default for name in ("inner_px", "outer_px", "min_px"))
    out = np.empty(cells.size)
    for chosen, sizes, ring in ring_pixels(cells, np.asarray(labels) == 0, images, inner, outer):
        ends = np.cumsum(sizes)
        for index, start, stop in zip(chosen.tolist(), (ends - sizes).tolist(), ends.tolist()):
            if stop - start >= least:
                out[index] = np.median(ring[start:stop])
            else:
                frame = cells.frame[index]
                out[index] = cell_background(labels[frame], images[frame], int(cells.label[index]))
    return out


def remove_outline_size(light, area) -> np.ndarray:
    """One cell's light with its straight-line dependence on outline size taken off.

    The level at the cell's mean size is kept. An outline that never changes
    size leaves the light as it is.
    """
    light, area = np.asarray(light, float), np.asarray(area, float)
    seen = np.isfinite(light) & np.isfinite(area)
    out = np.where(seen, light, np.nan)
    if seen.sum() < 3:
        return out
    away = area - area[seen].mean()
    if away[seen].std() <= 1e-6 * abs(area[seen].mean()):
        return out
    slope = away[seen] @ (light[seen] - light[seen].mean()) / (away[seen] @ away[seen])
    return out - slope * away


def light_values(name: str, total, area, background=None) -> np.ndarray:
    """One cell's trace of a named light measure from its summed light, size and background.

    For ``total`` all three belong to the bigger outline (:func:`bigger_outline_light`).
    """
    light_measure(name)
    total, area = np.asarray(total, float), np.asarray(area, float)
    if name == "total_with_background":
        return total
    corrected = total - np.asarray(background, float) * area
    if name == "per_pixel":
        return corrected / area
    return remove_outline_size(corrected, area) if name == "total_size_removed" else corrected


def add_light_measures(table, *, area=None, identity="identity", frame="frame_index", wanted=None):
    """``table`` with every light measure it has the inputs for, and their three-frame means.

    Columns already present are left alone, so a run saved before these
    measures existed gains only what it lacks. ``wanted`` limits the work to
    the measures whose columns it names, plus the default one.
    """
    keys = [identity] if isinstance(identity, str) else list(identity)
    if {*keys, frame} - set(table):
        return table
    size = table["area_px"] if area is None and "area_px" in table else area
    size_removed = LIGHT_MEASURES["total_size_removed"].column
    total = LIGHT_MEASURES["total_as_drawn"].column
    chosen = [m for name, m in LIGHT_MEASURES.items() if wanted is None
              or name == DEFAULT_LIGHT_MEASURE or m.column in wanted or m.mean3 in wanted]
    needs_size = (size_removed not in table and total in table and size is not None
                  and LIGHT_MEASURES["total_size_removed"] in chosen)
    means = [m for m in chosen if m.mean3 not in table
             and (m.column in table or (m.column == size_removed and needs_size))]
    if not needs_size and not means:
        return table
    table = table.reset_index(drop=True)
    fresh = {}
    frames = table[frame].to_numpy(int)
    cells = table.groupby(keys, sort=False).ngroup().to_numpy()
    if needs_size:
        size = np.asarray(size, float)
        light = table[total].to_numpy(float)
        fresh[size_removed] = np.full(len(table), np.nan)
        for rows in table.groupby(keys, sort=False).indices.values():
            fresh[size_removed][rows] = remove_outline_size(light[rows], size[rows])
    # One pass over all cells: each starts well beyond the last frame of the one
    # before it, so no window reaches from one cell into the next.
    clock = frames - frames.min() + cells * (int(np.ptp(frames)) + 10) if len(table) else frames
    order = np.argsort(clock, kind="stable")
    for measure in means:
        values = fresh[measure.column] if measure.column in fresh else table[measure.column].to_numpy(float)
        fresh[measure.mean3] = np.empty(len(table))
        fresh[measure.mean3][order] = centered_frame_mean(values[order], clock[order])
    return table.assign(**fresh)
