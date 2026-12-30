"""Exclusive expanded cell outlines and local-background total intensity."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt
from skimage.segmentation import expand_labels
from .._frame_reader import MadeStack, open_stack
from .mask_io import paired, clock
from .fixed_apertures import digest
from .pieces import Pieces, identities_in, in_threads, nearest_other_cell, pixels_within, ring_pixels

#: Frames measured together. No cell's numbers depend on another frame.
TOGETHER = 32

METHOD_VERSION = "2026-10-08-exclusive-expanded-outlines-v2"


def expand_frame(labels, margin_px=3., blocked=None):
    """Assign each added pixel to its nearest original cell, at most once.

    Every supplied identity competes, including cells not selected for analysis.
    Exact ties use the deterministic distance-transform ordering. Original
    pixels are retained. Optional untracked foreground blocks added pixels.
    """
    if not np.isfinite(margin_px) or margin_px < 0:
        raise ValueError("margin_px must be finite and nonnegative")
    a = np.asarray(labels)
    if a.ndim != 2 or not np.issubdtype(a.dtype, np.integer) or a.min() < 0:
        raise ValueError("labels must be a nonnegative integer image")
    out = _spread(a, float(margin_px)) if margin_px <= 12 else expand_labels(a, distance=margin_px)
    if blocked is not None:
        blocked = np.asarray(blocked, dtype=bool)
        if blocked.shape != a.shape:
            raise ValueError("blocked foreground must match labels")
        out[blocked & (a == 0)] = 0
    return out


def _spread(labels, margin):
    """``skimage.segmentation.expand_labels`` for a short distance.

    The nearest labelled pixel to an empty one always has an empty pixel beside
    it, so only those are spread, furthest first so that nearer ones win. At
    the same distance the library keeps the lower column and then the lower
    row, so those are written last.
    """
    height, width = labels.shape
    reach = int(np.floor(margin))
    steps = sorted((dy * dy + dx * dx, -dx, -dy) for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)
                   if (dy or dx) and np.sqrt(float(dy * dy + dx * dx)) <= margin)
    out = np.zeros((height + 2 * reach, width + 2 * reach), labels.dtype)
    if reach:
        framed = np.pad(labels, 1, mode="edge")
        beside = ((framed[:-2, 1:-1] == 0) | (framed[2:, 1:-1] == 0)
                  | (framed[1:-1, :-2] == 0) | (framed[1:-1, 2:] == 0)) & (labels != 0)
        y, x = np.nonzero(beside)
        value = labels[y, x]
        at = (y + reach) * out.shape[1] + x + reach
        flat = out.reshape(-1)
        for _, left, up in reversed(steps):
            flat[at - up * out.shape[1] - left] = value
        out = out[reach:reach + height, reach:reach + width]
    return np.where(labels != 0, labels, out).astype(labels.dtype, copy=False)


def check_options(margin_px, background_inner_px, background_outer_px, min_background_px, background_statistic):
    """Refuse settings the measurement cannot use, even when all frames are empty."""
    if background_statistic not in {"mean", "median"}:
        raise ValueError("background_statistic must be mean or median")
    if not (np.isfinite(background_inner_px) and np.isfinite(background_outer_px)
            and 0 <= background_inner_px < background_outer_px):
        raise ValueError("background radii require 0 <= inner < outer")
    if isinstance(min_background_px, bool) or int(min_background_px) != min_background_px or min_background_px < 1:
        raise ValueError("min_background_px must be a positive integer")
    if not np.isfinite(margin_px) or margin_px < 0:
        raise ValueError("margin_px must be finite and nonnegative")


def analyse(raw, labels, *, identities=(), source_frame_offset=0,
            frame_interval_h=.5, margin_px=3., background_inner_px=4.,
            background_outer_px=12., min_background_px=25, background_statistic="mean", blocked=None):
    """Compare original total, expanded total and background-corrected total.

    Background is the mean of finite unclaimed pixels 4--12 pixels beyond
    the expanded outline, excluding every cell's expansion and blocked
    foreground. Too little background yields a missing corrected measurement;
    negative corrected totals are retained. No temporal or image filtering.
    """
    def together(shape, dtype, masks):
        expanded, end = np.zeros(shape, dtype), 0
        for some in masks:
            expanded[end:end + len(some)] = some
            end += len(some)
        return expanded

    return _analyse(raw, labels, together, identities=identities, source_frame_offset=source_frame_offset,
                    frame_interval_h=frame_interval_h, margin_px=margin_px, background_inner_px=background_inner_px,
                    background_outer_px=background_outer_px, min_background_px=min_background_px,
                    background_statistic=background_statistic, blocked=blocked)


def _analyse(raw, labels, keep, *, identities, source_frame_offset, frame_interval_h, margin_px,
             background_inner_px, background_outer_px, min_background_px, background_statistic, blocked):
    """:func:`analyse`, with ``keep(shape, dtype, masks)`` as the answer's enlarged masks.

    ``masks`` gives short runs of finished frames, measured as they are asked for.
    """
    offset, cadence = clock(source_frame_offset, frame_interval_h)
    check_options(margin_px, background_inner_px, background_outer_px, min_background_px, background_statistic)
    raw, labels = paired(raw, labels, offset)
    available = set(identities_in(labels))
    chosen = tuple(dict.fromkeys(map(int, identities))) or tuple(sorted(available))
    if not chosen or set(chosen) - available:
        raise ValueError("identities must name existing saved cells")
    if blocked is not None and tuple(np.shape(blocked)) != tuple(labels.shape):
        raise ValueError("blocked stack must match labels")
    # Label frames that have an image beside them, and those images.
    low, high = max(0, -offset), min(len(labels), len(raw) - offset)
    parts = []

    def measured():
        for first in range(low, high, TOGETHER):
            some = slice(first, min(high, first + TOGETHER))
            seen, images = np.asarray(labels[some]), np.asarray(raw[some.start + offset:some.stop + offset])
            obstacles = np.asarray(blocked[some], dtype=bool) if blocked is not None else None
            grown = expand_frames(seen, margin_px, obstacles, np.zeros_like(seen))
            part = cells_light(images, seen, obstacles, grown, margin_px, background_inner_px,
                               background_outer_px, min_background_px, background_statistic)
            if part:
                parts.append(dict(part, frame=part["frame"] + first - low))
            yield grown

    def masks():
        # Frames without an image beside them stay empty.
        nothing = np.zeros((1, *labels.shape[1:]), labels.dtype)
        yield from (nothing for _ in range(min(low, len(labels))))
        yield from measured()
        yield from (nothing for _ in range(max(high, min(low, len(labels))), len(labels)))

    expanded = keep(labels.shape, labels.dtype, masks())
    found = {name: np.concatenate([part[name] for part in parts]) for name in parts[0]} if parts else {}
    table = cells_table(found, chosen, len(raw), offset, low, cadence, background_statistic)
    return dict(table=table, expanded_labels=expanded,
                identities=chosen, source_frame_offset=offset, frame_interval_h=cadence,
                margin_px=float(margin_px), background_statistic=background_statistic, background_inner_px=float(background_inner_px),
                background_outer_px=float(background_outer_px), min_background_px=int(min_background_px))


def expand_frames(labels, margin_px, blocked, out):
    """:func:`expand_frame` of every frame, into ``out``."""
    def enlarge(index):
        out[index] = expand_frame(labels[index], margin_px, blocked[index] if blocked is not None else None)
    in_threads(enlarge, range(len(labels)))
    return out


def grown_light(images, bigger, blocked=None, *, inner=4., outer=12., minimum=25, statistic="mean"):
    """Total light and local background per pixel of every enlarged cell.

    ``bigger`` is the :class:`~.pieces.Pieces` of the enlarged outlines of ``images``.
    """
    grown = bigger.labels

    def free(index):
        empty = (grown[index] == 0) & np.isfinite(np.asarray(images[index], dtype=float))
        return empty if blocked is None else empty & ~blocked[index]

    empty = MadeStack(grown.shape, free)
    middle, background = np.full(bigger.size, np.nan), np.full(bigger.size, np.nan)
    background_px = np.zeros(bigger.size, dtype=np.int64)
    for chosen, sizes, ring in ring_pixels(bigger, empty, images, inner, outer):
        background_px[chosen] = sizes
        ends = np.cumsum(sizes)
        enough = sizes >= minimum
        for index, start, stop in zip(chosen[enough].tolist(), (ends - sizes)[enough].tolist(), ends[enough].tolist()):
            middle[index] = np.median(ring[start:stop])
            background[index] = middle[index] if statistic == "median" else np.mean(ring[start:stop])
    with np.errstate(invalid="ignore", over="ignore"):
        total = bigger.totals(images)
    return dict(expanded_area_px=bigger.count, expanded_integrated_density=total, background_median=middle,
                background_per_pixel=background, background_px=background_px)


def cells_light(images, labels, blocked, grown, margin_px, inner, outer, minimum, statistic):
    """Every column of the table for every cell of every frame; ``grown`` is already enlarged."""
    # Every original pixel is kept, so the enlarged cells are the same cells in
    # the same order.
    cells, bigger = Pieces(labels), Pieces(grown)
    if not cells.size:
        return {}
    height, width = cells.shape
    edge = np.minimum.reduce([cells.y0, cells.x0, height - cells.y1, width - cells.x1])
    light = grown_light(images, bigger, blocked, inner=inner, outer=outer, minimum=minimum, statistic=statistic)
    total, background = light["expanded_integrated_density"], light["background_per_pixel"]
    with np.errstate(invalid="ignore", over="ignore"):
        original = cells.totals(images)
        corrected = total - background * bigger.count
    return dict(
        light, frame=cells.frame, label=cells.label, area_px=cells.count, integrated_density=original,
        corrected_expanded_integrated_density=corrected,
        clipped_expansion_px=pixels_within(cells, float(margin_px)) - bigger.count,
        nearest_other_px=nearest_other_cell(cells), edge_limited=edge < margin_px,
        status=np.where(~np.isfinite(total), "invalid_signal",
                        np.where(~np.isfinite(background), "insufficient_background", "ok")).astype(object))


def cells_table(found, chosen, frames, offset, first, cadence, statistic):
    """One row per image and chosen cell, blank where the cell is absent."""
    chosen = np.asarray(chosen, dtype=np.int64)
    place = np.full((frames, len(chosen)), -1, dtype=np.int64)
    if found:
        order = np.argsort(chosen)
        at = np.searchsorted(chosen[order], found["label"])
        mine = at < len(chosen)
        mine[mine] = chosen[order][at[mine]] == found["label"][mine]
        place[found["frame"][mine] + first + offset, order[at[mine]]] = np.flatnonzero(mine)
    place = place.reshape(-1)
    present = place >= 0

    def filled(name, blank, whole=False):
        out = np.full(len(place), blank, dtype=np.int64 if whole and blank == 0 else np.float64)
        if found:
            out[present] = found[name][place[present]]
        return out

    source = np.repeat(np.arange(frames), len(chosen))
    status = np.full(len(place), "missing_mask", dtype=object)
    if found:
        status[present] = found["status"][place[present]]
    blank = np.nan
    return pd.DataFrame(dict(
        identity=np.tile(chosen, frames), source_frame_index=source, frame_index=source - offset,
        hours=source * cadence, mask_present=present,
        area_px=filled("area_px", 0 if present.all() else blank, True),
        expanded_area_px=filled("expanded_area_px", 0 if present.all() else blank, True),
        integrated_density=filled("integrated_density", blank),
        expanded_integrated_density=filled("expanded_integrated_density", blank),
        background_median=filled("background_median", blank),
        background_per_pixel=filled("background_per_pixel", blank),
        background_statistic=np.full(len(place), statistic, dtype=object),
        background_px=filled("background_px", 0, True),
        corrected_expanded_integrated_density=filled("corrected_expanded_integrated_density", blank),
        clipped_expansion_px=filled("clipped_expansion_px", 0, True),
        nearest_other_px=filled("nearest_other_px", blank),
        edge_limited=filled("edge_limited", 0, True).astype(bool), status=status))


def background_mask(expanded, identity, inner=4., outer=12., blocked=None):
    """Exact local ring used for measurement and validation displays."""
    mask = expanded == identity
    if not mask.any():
        return np.zeros(expanded.shape, bool)
    distance = distance_transform_edt(~mask)
    ring = (distance > inner) & (distance <= outer) & (expanded == 0)
    if blocked is not None:
        ring &= ~np.asarray(blocked, dtype=bool)
    return ring


def measure(raw, labels, *, output_dir, identities=(), source_frame_offset=0,
            frame_interval_h=.5, margin_px=3., background_inner_px=4.,
            background_outer_px=12., min_background_px=25, background_statistic="mean", blocked=None, claim=""):
    """Write three measurements, exact expanded masks and a hashed receipt."""
    import tifffile
    out = Path(output_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    sources = []
    for role, path in (("raw", raw), ("labels", labels), ("blocked", blocked)):
        if path is not None:
            path = Path(path).resolve()
            sources.append(dict(role=role, path=str(path), sha256=digest(path)))
    ancestor = out
    while not ancestor.exists():
        ancestor = ancestor.parent
    sizes=[]
    for path in (raw, labels):
        with tifffile.TiffFile(path) as tf:
            series=tf.series[0]
            sizes.append(int(np.prod(series.shape))*series.dtype.itemsize)
    if shutil.disk_usage(ancestor).free < sizes[1] * 3 + sizes[0] * 2 + 256*1024**2:
        raise OSError("Insufficient space for expanded-outline outputs")
    from pymicroglia.guards import require_measurement
    require_measurement(raw)
    masks, pixels = open_stack(labels), open_stack(raw)
    obstacle = open_stack(blocked) if blocked is not None else None
    maskpath = out / "expanded_labels.tif"

    def save(shape, dtype, runs):
        out.mkdir(parents=True, exist_ok=True)
        try:
            tifffile.imwrite(maskpath, (frame for run in runs for frame in run), shape=shape, dtype=dtype,
                             compression="zlib", metadata={"axes": "TYX"})
        except BaseException:
            maskpath.unlink(missing_ok=True)  # half a file would refuse the next attempt
            raise

    result = _analyse(pixels, masks, save, identities=identities, source_frame_offset=source_frame_offset,
                     frame_interval_h=frame_interval_h, margin_px=margin_px,
                     background_inner_px=background_inner_px, background_outer_px=background_outer_px,
                     min_background_px=min_background_px, background_statistic=background_statistic, blocked=obstacle)
    table = out / "cell_frame.csv"
    result["table"].to_csv(table, index=False)
    settings = {k:v for k,v in result.items() if k not in {"table", "expanded_labels"}}
    report = dict(method_version=METHOD_VERSION, code_sha256=digest(__file__), claim=claim, inputs=sources,
                  settings=settings, measurement="original pixels; no temporal filtering",
                  overlap_policy="nearest original outline; all supplied identities compete; original pixels retained",
                  background_policy="finite local-ring " + background_statistic + "; excludes all expanded cells; no fallback",
                  limitations="Neighbour protection covers supplied labels and blocked foreground; undetected cells are not known.",
                  rows=len(result["table"]), outputs=[dict(path=str(p),sha256=digest(p)) for p in (table,maskpath)])
    (out / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    from pymicroglia._results import register_outputs
    register_outputs(out, stage="measure_expanded_outlines", inputs=sources, settings=settings)
    return report
