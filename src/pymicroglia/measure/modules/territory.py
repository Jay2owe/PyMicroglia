"""Per-pixel occupancy history across an entire recording.

Two questions, kept apart. How *much* ground a cell eventually held, split by
how often it held it - the core, fringe and transient bands - and what that
ground *looks like*: a tight disc around the body, or a sprawl along one axis
with the cell sitting at one end of it. The second set is ordinary
``regionprops`` on the union mask, the same call ``morphology`` makes on the
per-frame outline, so ``territory_circularity`` and ``circularity`` can be read
side by side and a cell whose patch is rounder than its own outline is one that
swept in every direction.

``count_unclaimed_as_visited`` applies to the field-wide ``revisit_count``
stack only. The per-cell union is built from ``labels == identity``, so a
foreground pixel that carries no name is ground the field was visited on and
nobody's territory. The two genuinely mean different things and are left
disagreeing on purpose; on the pinned movie 880 cell-frames (10.7%) are
``unclaimed``.

Ported from Motion's ``analysis/modules/territory.py`` on 2026-09-21 (stage 04 of the Motion port); the arithmetic is unchanged.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.measure import regionprops

from pymicroglia.measure.context import MeasurementContext
from pymicroglia.measure.declare import Column, Output, measurement
from pymicroglia.measure.pieces import Pieces, in_threads, pieces_of

#: Bumped when this module's arithmetic changes; recorded in the run record.
METHOD_VERSION = "2026-09-21-territory-v1"


DEFAULTS = {
    "core_fraction": 0.8,
    "transient_fraction": 0.2,
    "count_unclaimed_as_visited": True,
    # Below this a union is a handful of pixels whose discrete perimeter is not
    # an estimate of anything, so the ratios built on it are dropped and the
    # sizes kept. The same reasoning, and the same default, as
    # ``morphology.min_area_px_for_shape_ratios``.
    "min_union_px_for_shape": 8,
    # No outline can be rounder than a circle. Above this the discrete
    # perimeter estimator has failed, which it does on a territory small enough
    # to be a few pixels square. Same cap, same reasoning, as
    # ``morphology.max_plausible_circularity``.
    "max_plausible_circularity": 1.15,
}


def _union_shape(union: np.ndarray, max_circularity: float, corner: tuple[int, int] = (0, 0)) -> dict:
    """Form of the eventual footprint, measured the way an outline is.

    ``regionprops`` on a single-label mask, so disconnected pieces are one
    region: a cell that was pinched into two blobs still has one territory.
    ``territory_radius_p95_px`` is the 95th percentile of the distance from the
    patch's own centre to its pixels - how far the footprint reaches, without
    one stray pixel setting the number. ``corner`` is where the image given
    sits in the whole field.
    """
    coordinates = np.argwhere(union) + np.asarray(corner)
    if coordinates.size == 0:
        return {}
    centre = coordinates.mean(axis=0)
    radii = np.hypot(coordinates[:, 0] - centre[0], coordinates[:, 1] - centre[1])
    region = regionprops(union.astype(np.uint8))[0]
    perimeter = float(region.perimeter)
    area = float(region.area)
    minor = float(region.axis_minor_length)
    circularity = 4.0 * np.pi * area / perimeter ** 2 if perimeter > 0 else np.nan
    return {
        "union_perimeter_px": perimeter,
        "territory_circularity": (
            circularity if np.isfinite(circularity) and circularity <= max_circularity
            else np.nan
        ),
        "territory_solidity": float(region.solidity),
        "territory_major_axis_px": float(region.axis_major_length),
        "territory_minor_axis_px": minor,
        "territory_aspect_ratio": (
            float(region.axis_major_length) / minor if minor > 0 else np.nan
        ),
        "territory_orientation_rad": float(region.orientation),
        "territory_centroid_y": float(centre[0]),
        "territory_centroid_x": float(centre[1]),
        "territory_radius_p95_px": float(np.percentile(radii, 95)),
        "territory_components": int(ndi.label(union, structure=np.ones((3, 3)))[1]),
    }


def _shared_ground(grounds: list[np.ndarray], size: int) -> list[tuple[tuple[int, int], int]]:
    """How many positions each pair of lists has in common, for pairs that share any."""
    if not grounds:
        return []
    owner = np.repeat(np.arange(len(grounds)), [len(g) for g in grounds])
    position = np.concatenate(grounds)
    several = np.bincount(position, minlength=size)[position] > 1
    owner, position = owner[several], position[several]
    order = np.lexsort((owner, position))
    owner, position = owner[order], position[order]
    keys, step = [], 1
    while step < len(owner):
        same = np.flatnonzero(position[step:] == position[:-step])
        if not len(same):
            break
        keys.append(owner[same] * len(grounds) + owner[same + step])
        step += 1
    if not keys:
        return []
    key, count = np.unique(np.concatenate(keys), return_counts=True)
    return [(divmod(int(k), len(grounds)), int(n)) for k, n in zip(key, count)]


def _two_sided_permutation_p(null: np.ndarray, observed: float) -> float:
    """Return a plus-one, two-sided empirical permutation p-value."""
    finite = np.asarray(null, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or not np.isfinite(observed):
        return float("nan")
    lower = (1.0 + np.count_nonzero(finite <= observed)) / (finite.size + 1.0)
    upper = (1.0 + np.count_nonzero(finite >= observed)) / (finite.size + 1.0)
    return float(min(1.0, 2.0 * min(lower, upper)))


def _covered(footprints: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """Pixels covered so far after each step, for every order of the footprints."""
    packed = np.packbits(footprints, axis=1)
    packed = np.pad(packed, ((0, 0), (0, -packed.shape[1] % 8)))
    words = np.ascontiguousarray(packed).view(np.uint64)
    out = np.empty(orders.shape, dtype=np.int64)
    step = max(1, 4_000_000 // max(1, words.size))

    def work(start):
        some = slice(start, start + step)
        running = np.bitwise_or.accumulate(words[orders[some]], axis=1)
        out[some] = _bits_set(running).sum(axis=2, dtype=np.int64)

    in_threads(work, range(0, len(orders), step))
    return out


def _bits_set(words: np.ndarray) -> np.ndarray:
    """How many bits are on along the last axis, before summing it."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(words)
    return _BITS_IN_BYTE[words.view(np.uint8)]


_BITS_IN_BYTE = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1)


#: Shuffled orders whose curves are compared across cells in one go.
SHUFFLES_TOGETHER = 50


def coverage_order_permutation_test(
    occupancy_by_unit: Mapping[Any, Any],
    *,
    shuffles: int = 1_000,
    random_state: int = 20_260_825,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Test whether territory is revealed differently from permuted frame order.

    Each unit maps to a boolean ``(frame, row, column)`` occupancy stack. The
    null reorders that unit's non-empty footprints among the same active frame
    positions, preserving footprints and gaps while removing temporal order.
    """
    if int(shuffles) < 100:
        raise ValueError("shuffles must be at least 100")
    if not occupancy_by_unit:
        raise ValueError("occupancy_by_unit must contain at least one unit")

    generator = np.random.default_rng(int(random_state))
    prepared: list[tuple[Any, np.ndarray, np.ndarray, np.ndarray]] = []
    n_frames: int | None = None
    for unit, values in occupancy_by_unit.items():
        mask = np.asarray(values, dtype=bool)
        if mask.ndim != 3:
            raise ValueError(f"occupancy for {unit!r} must have shape (frame, row, column)")
        if n_frames is None:
            n_frames = int(mask.shape[0])
        elif mask.shape[0] != n_frames:
            raise ValueError("all occupancy stacks must contain the same number of frames")
        active_indices = np.flatnonzero(mask.any(axis=(1, 2)))
        union = mask.any(axis=0)
        if active_indices.size and np.any(union):
            prepared.append((unit, mask, active_indices, union))

    if n_frames is None or n_frames == 0:
        raise ValueError("occupancy stacks must contain at least one frame")
    unit_columns = [
        "unit", "observed_auc", "permutation_median_auc", "auc_difference",
        "permutation_auc_lo", "permutation_auc_hi", "p_value",
        "active_frames", "union_px",
    ]
    curve_columns = [
        "unit", "frame_index", "observed_coverage_fraction",
        "observed_population_median", "permutation_median",
        "permutation_lo", "permutation_hi",
    ]
    if not prepared:
        return pd.DataFrame(columns=unit_columns), pd.DataFrame(columns=curve_columns), {
            "status": "no_eligible_units",
            "units": 0,
            "shuffles": int(shuffles),
            "random_state": int(random_state),
        }

    unit_rows: list[dict[str, Any]] = []
    observed_curves: list[np.ndarray] = []
    null_counts: list[tuple[np.ndarray, np.ndarray, float]] = []
    observed_aucs: list[float] = []
    null_aucs: list[np.ndarray] = []
    units: list[Any] = []

    for unit, mask, active_indices, union in prepared:
        active_masks = mask[active_indices][:, union]
        first_active_slot = np.argmax(active_masks, axis=0)
        first_full_frame = active_indices[first_active_slot]
        observed_counts = np.bincount(first_full_frame, minlength=n_frames)
        observed_curve = np.cumsum(observed_counts, dtype=float) / float(union.sum())

        order = np.argsort(
            generator.random((int(shuffles), active_indices.size)), axis=1
        )
        # Each frame shows what had been covered by its latest active slot.
        latest = np.searchsorted(active_indices, np.arange(n_frames), side="right") - 1
        null_curve = np.zeros((int(shuffles), n_frames), dtype=float)
        covered = _covered(active_masks, order)
        null_curve[:, latest >= 0] = covered[:, latest[latest >= 0]]
        null_curve /= float(union.sum())

        observed_auc = float(np.mean(observed_curve))
        null_auc = np.mean(null_curve, axis=1)
        null_auc_median = float(np.median(null_auc))
        unit_rows.append(
            {
                "unit": unit,
                "observed_auc": observed_auc,
                "permutation_median_auc": null_auc_median,
                "auc_difference": observed_auc - null_auc_median,
                "permutation_auc_lo": float(np.quantile(null_auc, 0.025)),
                "permutation_auc_hi": float(np.quantile(null_auc, 0.975)),
                "p_value": _two_sided_permutation_p(null_auc, observed_auc),
                "active_frames": int(active_indices.size),
                "union_px": int(union.sum()),
            }
        )
        units.append(unit)
        observed_curves.append(observed_curve)
        null_counts.append((covered.astype(np.min_scalar_type(int(union.sum()))), latest, float(union.sum())))
        observed_aucs.append(observed_auc)
        null_aucs.append(null_auc)

    observed_matrix = np.stack(observed_curves)
    observed_population = np.median(observed_matrix, axis=0)
    null_population = np.empty((int(shuffles), n_frames))
    for low in range(0, int(shuffles), SHUFFLES_TOGETHER):
        some = slice(low, low + SHUFFLES_TOGETHER)
        null_population[some] = np.median(np.stack([
            np.where(latest >= 0, covered[some][:, latest], 0).astype(float) / size for covered, latest, size in null_counts]), axis=0)
    permutation_median = np.median(null_population, axis=0)
    permutation_lo = np.quantile(null_population, 0.025, axis=0)
    permutation_hi = np.quantile(null_population, 0.975, axis=0)

    curve_tables = []
    for unit, curve in zip(units, observed_curves, strict=True):
        curve_tables.append(
            pd.DataFrame(
                {
                    "unit": unit,
                    "frame_index": np.arange(n_frames, dtype=int),
                    "observed_coverage_fraction": curve,
                    "observed_population_median": observed_population,
                    "permutation_median": permutation_median,
                    "permutation_lo": permutation_lo,
                    "permutation_hi": permutation_hi,
                }
            )
        )

    observed_population_auc = float(np.median(np.asarray(observed_aucs)))
    null_population_auc = np.median(np.stack(null_aucs), axis=0)
    null_median_auc = float(np.median(null_population_auc))
    summary = {
        "status": "ok",
        "units": len(units),
        "shuffles": int(shuffles),
        "random_state": int(random_state),
        "test": "two-sided frame-order permutation test",
        "null_hypothesis": (
            "cumulative territory coverage is unchanged when each unit's observed "
            "footprints are reordered among the same active frames"
        ),
        "statistic": "median per-unit area under the cumulative coverage curve",
        "observed_median_auc": observed_population_auc,
        "permutation_median_auc": null_median_auc,
        "auc_difference": observed_population_auc - null_median_auc,
        "p_value": _two_sided_permutation_p(null_population_auc, observed_population_auc),
    }
    return pd.DataFrame(unit_rows), pd.concat(curve_tables, ignore_index=True), summary


#: Territory splits into three bands by how often a pixel was occupied - core,
#: fringe, transient - and the roles follow that reading rather than the module
#: name: the core is the ``stable`` colour because it is the part of the cell
#: that stays, and the fringe the ``motility`` one because it is the part that
#: moves. The per-pixel stacks this module also returns are images, not tables,
#: and carry no columns to declare.
PRODUCES = (
    # territory - one row per cell
    Column("observed_frames", "Frames the cell was seen in", "frames", "reference"),
    Column("union_px", "Eventual territory", "px", "surveillance"),
    Column("core_px", "Frequently occupied territory", "px", "stable"),
    Column("fringe_px", "Intermittently occupied territory", "px", "motility"),
    Column("transient_px", "Briefly occupied territory", "px", "surveillance"),
    Column("core_share", "Frequently occupied share of eventual territory", "fraction", "stable"),
    Column("half_coverage_hours", "Time to reach half of eventual territory", "h", "surveillance"),
    Column("saturation_hours", "Time to reach near-complete territory", "h", "surveillance"),
    # territory, the shape of that ground rather than the amount of it.
    # `core_share` and `territory_solidity` are the pair most likely to be
    # taken for each other: the first is how *often* the pixels were occupied,
    # the second how ragged the outline around them is. A cell can hold a
    # ragged patch faithfully, or sweep a smooth one once.
    Column("union_perimeter_px", "Outline of the eventual territory", "px", "surveillance"),
    Column("territory_circularity", "Roundness of the eventual territory", "0-1", "surveillance"),
    Column("territory_solidity", "Territory filled of the hull around it", "0-1", "surveillance"),
    Column("territory_major_axis_px", "Territory major axis", "px", "surveillance"),
    Column("territory_minor_axis_px", "Territory minor axis", "px", "surveillance"),
    Column("territory_aspect_ratio", "Territory elongation", "ratio", "surveillance"),
    Column("territory_orientation_rad", "Territory orientation", "rad", "surveillance"),
    Column("territory_centroid_y", "Territory centre, y", "px", "surveillance"),
    Column("territory_centroid_x", "Territory centre, x", "px", "surveillance"),
    Column("territory_radius_p95_px", "Territory reach from its own centre", "px", "surveillance"),
    Column("territory_components", "Disconnected pieces of the territory", "count", "surveillance"),
    Column("territory_centroid_offset_px",
           "Cell's usual position from the centre of its territory", "px", "surveillance"),
    Column("territory_overlap_px", "Territory shared with any other cell", "px", "surveillance"),
    Column("territory_overlap_share", "Shared share of eventual territory", "fraction", "surveillance"),
    Column("territory_sharing_cells", "Cells sharing any ground", "count", "surveillance"),
    # territory_frame - one row per cell per frame
    Column("cumulative_unique_px", "Territory reached so far", "px", "surveillance"),
    Column("new_px", "Territory reached for the first time", "px", "surveillance"),
    Column("revisit_fraction", "Occupied pixels visited before", "fraction", "surveillance"),
    # territory_overlap - one row per pair of cells that share any ground. The
    # pair keys are spelled the way `contacts` spells them, because a reader
    # joining the two tables should not have to translate between them.
    Column("identity_a", "First cell of the pair", "", "reference"),
    Column("identity_b", "Second cell of the pair", "", "reference"),
    Column("shared_territory_px", "Ground both cells held at some point", "px", "surveillance"),
    Column("shared_territory_share_a",
           "Shared share of the first cell's territory", "fraction", "surveillance"),
    Column("shared_territory_share_b",
           "Shared share of the second cell's territory", "fraction", "surveillance"),
)


#: ``territory_overlap`` is a file rather than a fold because it is keyed on a
#: pair and no roll-up is. It is sparse on purpose: only pairs that share at
#: least one pixel get a row, which on the pinned movie is 177 of the 3,403
#: possible pairs. A dense table would be 95% zeros, and the zeros are the
#: uninteresting half - microglia hold non-overlapping domains, so the question
#: is which cells break that, not which cells keep it.
WRITES = (
    Output("territory",         grain=("identity",),               fold=True),
    Output("territory_frame",   grain=("identity", "frame_index"), fold=True),
    Output("territory_overlap", grain=("identity_a", "identity_b")),
)


@measurement(
    name="territory",
    description="Per-pixel revisit, first ownership and per-cell cumulative coverage",
    requires=("labels",),
    defaults=DEFAULTS,
    produces=PRODUCES,
    writes=WRITES,
)
def measure(context: MeasurementContext) -> dict[str, pd.DataFrame | np.ndarray]:
    params = {**DEFAULTS, **context.module_params("territory")}
    core_fraction = float(params["core_fraction"])
    transient_fraction = float(params["transient_fraction"])
    if not 0 <= transient_fraction <= core_fraction <= 1:
        raise ValueError("territory fractions must satisfy 0 <= transient <= core <= 1")

    labels = context.labels
    shape = labels.shape[1:]
    height, width = shape
    visited = np.zeros(shape, dtype=np.int64)
    count_unclaimed = bool(params["count_unclaimed_as_visited"]) and context.unclaimed is not None
    for frame_index in range(context.n_frames):
        foreground = labels[frame_index] > 0
        if count_unclaimed:
            foreground |= context.unclaimed[frame_index] > 0
        visited += foreground
    revisit_count = visited.astype(np.uint32)
    never = (visited == 0).astype(np.uint8)

    pieces = pieces_of(context)
    # The earliest frame is written last, so it is the one that stays.
    first_owner = np.zeros(shape, dtype=np.uint32)
    position = pieces.y.astype(np.int64) * width + pieces.x
    first_owner.reshape(-1)[position[::-1].copy()] = np.repeat(pieces.label, pieces.count)[::-1].copy()

    frame_columns: list[dict] = []
    territory_rows: list[dict] = []
    #: Each cell's whole ground, as sorted positions in the flattened field.
    unions: dict[int, np.ndarray] = {}
    owner_count = np.zeros(shape, dtype=np.uint16)
    order = np.lexsort((pieces.frame, pieces.label))
    names, begins = np.unique(pieces.label[order], return_index=True)
    held = dict(zip(names.tolist(), np.split(order, begins[1:])))
    for identity in sorted({*context.identities, *held}):
        if identity == 0:
            # Normal input identities exclude background; retain the historical
            # direct-call behaviour when a caller explicitly includes it.
            background = Pieces(np.asarray(labels) == 0)
            source, chosen = background, np.arange(background.size)
        else:
            source, chosen = pieces, held.get(identity)
        if chosen is None or not len(chosen):
            continue
        occupied_frames = source.frame[chosen]
        area = source.count[chosen]
        pixel = source.pixels(chosen)
        when = np.repeat(np.arange(len(chosen)), area)
        observed = len(chosen)

        # All the cell's pixels on the smallest box that holds its whole ground.
        top, left = int(source.y0[chosen].min()), int(source.x0[chosen].min())
        box = (int(source.y1[chosen].max()) - top, int(source.x1[chosen].max()) - left)
        at = (source.y[pixel] - top).astype(np.int64) * box[1] + source.x[pixel] - left
        counts = np.bincount(at, minlength=box[0] * box[1])
        first_seen = np.full(box[0] * box[1], -1)
        first_seen[at[::-1].copy()] = when[::-1].copy()
        union = counts > 0
        new_px = np.bincount(first_seen[union], minlength=observed)
        cumulative_counts = np.cumsum(new_px)
        frame_columns.append({
            "identity": np.full(observed, identity),
            "frame_index": occupied_frames,
            "hours": context.scale.hours(occupied_frames + context.source_frame_offset),
            "cumulative_unique_px": cumulative_counts,
            "new_px": new_px,
            "revisit_fraction": (area - new_px) / area,
        })

        core = counts >= max(1, int(np.ceil(core_fraction * observed)))
        transient = union & (counts < max(1, transient_fraction * observed))
        fringe = union & ~core & ~transient
        union_px = int(union.sum())

        def first_hour(target: float) -> float:
            reached = np.flatnonzero(cumulative_counts >= target)
            if not len(reached):
                return float("nan")
            return context.scale.hours(int(occupied_frames[reached[0]]) + context.source_frame_offset)

        row = {
            "identity": identity,
            "observed_frames": observed,
            "union_px": union_px,
            "core_px": int(core.sum()),
            "fringe_px": int(fringe.sum()),
            "transient_px": int(transient.sum()),
            "core_share": float(core.sum() / union_px) if union_px else np.nan,
            "half_coverage_hours": first_hour(0.5 * union_px),
            "saturation_hours": first_hour(0.95 * union_px),
        }
        if union_px >= int(params["min_union_px_for_shape"]):
            shape_columns = _union_shape(
                union.reshape(box), float(params["max_plausible_circularity"]), (top, left))
            row.update(shape_columns)
            # Where the cell was, frame by frame, kept only to answer whether
            # it sits in the middle of its patch or at one edge. The median of
            # these is deliberately not ``motility``'s soma centre: this module
            # reads pixels and nothing else, and a plain centroid is the centre
            # of the same outline the territory is built from.
            typical = np.median(np.stack([source.centre_y[chosen], source.centre_x[chosen]], axis=1), axis=0)
            row["territory_centroid_offset_px"] = float(
                np.hypot(shape_columns["territory_centroid_y"] - typical[0],
                         shape_columns["territory_centroid_x"] - typical[1])
            )
        territory_rows.append(row)
        y, x = np.divmod(np.flatnonzero(union), box[1])
        unions[identity] = (y + top) * width + x + left
        if identity:
            owner_count.reshape(-1)[unions[identity]] += 1

    # Which cells share ground with which. Only ground with more than one
    # owner can be shared, so only that is looked at, and only the pairs that
    # touch are written: the file says who overlaps rather than asking a reader
    # to filter 3,403 rows down to the 177 that do.
    overlap_rows: list[dict] = []
    shared_px: dict[int, int] = {}
    sharing_cells: dict[int, int] = {}
    ordered = sorted(unions)
    together = _shared_ground([unions[identity] for identity in ordered], height * width)
    for (position, other_position), both in together:
        identity, other = ordered[position], ordered[other_position]
        overlap_rows.append(
            {
                "identity_a": identity,
                "identity_b": other,
                "shared_territory_px": both,
                "shared_territory_share_a": both / float(len(unions[identity])),
                "shared_territory_share_b": both / float(len(unions[other])),
            }
        )
        sharing_cells[identity] = sharing_cells.get(identity, 0) + 1
        sharing_cells[other] = sharing_cells.get(other, 0) + 1

    # The per-cell total is the ground shared with *anybody*, not the sum of
    # the pairwise overlaps: a pixel three cells all held would otherwise be
    # counted twice and could push the share above 1. ``owner_count`` above is
    # already how many cells ever held each pixel, so more than one owner is
    # the whole test.
    contested = owner_count.reshape(-1) > 1
    for identity in ordered:
        shared_px[identity] = int(np.count_nonzero(contested[unions[identity]]))

    for row in territory_rows:
        identity = row["identity"]
        if identity not in unions:
            continue
        row["territory_overlap_px"] = shared_px.get(identity, 0)
        row["territory_overlap_share"] = (
            shared_px.get(identity, 0) / row["union_px"] if row["union_px"] else np.nan
        )
        row["territory_sharing_cells"] = sharing_cells.get(identity, 0)

    return {
        "territory": pd.DataFrame(territory_rows),
        "territory_frame": pd.DataFrame({
            name: np.concatenate([part[name] for part in frame_columns]) for name in frame_columns[0]
        } if frame_columns else []),
        "territory_overlap": pd.DataFrame(
            overlap_rows,
            columns=["identity_a", "identity_b", "shared_territory_px",
                     "shared_territory_share_a", "shared_territory_share_b"],
        ),
        "revisit_count": revisit_count,
        "first_owner": first_owner,
        "owner_count": owner_count,
        "never_visited": never,
    }

