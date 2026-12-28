"""Geometric contact between identity pairs, frame by frame.

Ported from Motion's ``analysis/modules/contacts.py`` on 2026-09-21 (stage 04 of the Motion port); the arithmetic is unchanged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymicroglia.measure.fields import longest_run as _longest_run
from pymicroglia.measure.context import MeasurementContext
from pymicroglia.measure.declare import Column, Output, measurement
from pymicroglia.measure.pieces import in_threads, pieces_of

#: Bumped when this module's arithmetic changes; recorded in the run record.
METHOD_VERSION = "2026-09-21-contacts-v1"


DEFAULTS = {
    "dilation_px": 2,
    "min_shared_boundary_px": 1,
    "include_unclaimed": False,
}

# ``_longest_run`` moved to ``analysis.fields`` when ``object_geometry`` needed
# the same count of consecutive observed frames. Same arithmetic, one copy.


#: A row here is a *pair*, not a cell, which is why both identities are named
#: rather than one being the index. ``dilation_px`` is on every row because
#: contact is a threshold and not an observation: two cells that touch at three
#: pixels of dilation and not at one are a different claim, and a table that
#: dropped the setting would read as though there were only one.
PRODUCES = (
    Column("identity_a", "First cell of the pair", "", "reference"),
    Column("identity_b", "Second cell of the pair", "", "reference"),
    Column("dilation_px", "Dilation that counted as touching", "px", "reference"),
    # contacts_frame - one row per pair per frame
    Column("shared_boundary_px", "Shared boundary", "px", "surveillance"),
    Column("centroid_distance", "Distance between centroids", "px", "motility"),
    Column("overlap_px", "Pixels claimed by both", "px", "unclaimed"),
    Column("boundary_share_a", "Share of the first cell's boundary in contact", "fraction", "surveillance"),
    Column("boundary_share_b", "Share of the second cell's boundary in contact", "fraction", "surveillance"),
    Column("handoff_coincident", "A tracker handoff happened here", "0 or 1", "inferred"),
    # contacts - one row per pair over the recording
    Column("frames_in_contact", "Frames in contact", "frames", "surveillance"),
    Column("hours_in_contact", "Time in contact", "h", "surveillance"),
    Column("first_hour", "First contact", "h", "surveillance"),
    Column("last_hour", "Last contact", "h", "surveillance"),
    Column("longest_bout_frames", "Longest unbroken contact", "frames", "surveillance"),
    Column("mean_shared_boundary_px", "Shared boundary, mean", "px", "surveillance"),
)


WRITES = (
    Output("contacts",       grain=("identity_a", "identity_b", "dilation_px")),
    Output("contacts_frame", grain=("identity_a", "identity_b", "frame_index", "dilation_px")),
)


def _touching(frame_index: int, frame: np.ndarray, spots: list[tuple], dilations: list[int],
              minimum: int, context: MeasurementContext) -> list[dict]:
    """Every pair of cells in one frame whose outlines come within reach of each other.

    ``spots`` holds one ``(identities, y, x, owner, image)`` group for the cells
    and, when asked for, one for the foreground nobody claimed. Only outline
    pixels are looked from: the closest approach of two cells always starts at
    one, so no pair is missed, and what each pixel can see is a small window.
    """
    widest = max(dilations)
    images = [np.pad(image.astype(np.uint8) if image.dtype == bool else image, widest) for *_, image in spots]
    names = np.concatenate([identities for identities, *_ in spots])
    n = len(names)
    if n < 2:
        return []
    # Position in ``names`` for a label read off a padded image, or -1.
    lookup = np.full(int(names.max()) + 2, -1, dtype=np.int64)
    lookup[spots[0][0]] = np.arange(len(spots[0][0]))
    centres = np.empty((n, 2))
    boundary = np.zeros(n, dtype=np.int64)
    overlap = np.zeros((n, n), dtype=np.int64) if len(spots) > 1 else None
    base, looked, seen = 0, 0, [[] for _ in dilations]
    for group, (identities, y, x, owner, _) in enumerate(spots):
        size = len(identities)
        counts = np.bincount(owner, minlength=size)
        with np.errstate(invalid="ignore"):
            centres[base:base + size, 0] = np.bincount(owner, weights=y, minlength=size) / counts
            centres[base:base + size, 1] = np.bincount(owner, weights=x, minlength=size) / counts
        own = images[group]
        at = (y.astype(np.int64) + widest) * own.shape[1] + x + widest
        flat = own.reshape(-1)
        value = flat[at]
        # A pixel is on the outline when any of its eight neighbours is not the
        # same cell; outside the image counts as not the same cell.
        edge = np.zeros(len(at), dtype=bool)
        for step in (1, -1, own.shape[1], -own.shape[1], own.shape[1] + 1, own.shape[1] - 1,
                     -own.shape[1] + 1, -own.shape[1] - 1):
            edge |= flat[at + step] != value
        rim, rim_owner = at[edge], owner[edge] + base
        boundary[base:base + size] = np.bincount(owner[edge], minlength=size)
        numbers = np.arange(looked, looked + len(rim))
        looked += len(rim)
        for other, image in enumerate(images):
            other_flat = image.reshape(-1)
            for dy in range(-widest, widest + 1):
                for dx in range(-widest, widest + 1):
                    if group == other and dy == dx == 0:
                        continue
                    found = other_flat[rim + dy * own.shape[1] + dx]
                    there = np.flatnonzero(found)
                    if not len(there):
                        continue
                    target = lookup[found[there]] if other == 0 else np.full(len(there), n - 1)
                    differs = target != rim_owner[there]
                    if not differs.any():
                        continue
                    hit = np.stack([numbers[there[differs]], rim_owner[there[differs]], target[differs]], axis=1)
                    for slot, dilation in enumerate(dilations):
                        if max(abs(dy), abs(dx)) <= dilation:
                            seen[slot].append(hit)
        if group:
            under = images[0].reshape(-1)[at]
            inside = lookup[under[under > 0]]
            covered = np.bincount(inside, minlength=n)
            overlap[:, n - 1] += covered
            overlap[n - 1, :] += covered
        base += size

    rows: list[dict] = []
    # The unclaimed foreground is numbered 0, ahead of every cell.
    rank = np.argsort(np.argsort(names, kind="stable"))
    hours = context.scale.hours(frame_index + context.source_frame_offset)
    for dilation, hits in zip(dilations, seen):
        table = np.zeros((n, n), dtype=np.int64)
        if hits:
            hits = np.concatenate(hits)
            key = np.unique(hits[:, 0] * (n * n) + hits[:, 1] * n + hits[:, 2]) if len(hits) else hits
            table = np.bincount(key % (n * n), minlength=n * n).reshape(n, n)
        near = (table > 0) | (table.T > 0)
        if overlap is not None:
            near |= overlap > 0
        pairs = [(a, b) if rank[a] < rank[b] else (b, a) for a, b in zip(*np.nonzero(np.triu(near, 1)))]
        for a, b in sorted(pairs, key=lambda pair: (rank[pair[0]], rank[pair[1]])):
            contact_a_px, contact_b_px = int(table[a, b]), int(table[b, a])
            shared = max(contact_a_px, contact_b_px)
            if shared < minimum:
                continue
            boundary_a, boundary_b = int(boundary[a]), int(boundary[b])
            distance_px = float(np.linalg.norm(centres[a] - centres[b]))
            rows.append(
                {
                    "identity_a": int(names[a]),
                    "identity_b": int(names[b]),
                    "frame_index": frame_index,
                    "hours": hours,
                    "dilation_px": dilation,
                    "shared_boundary_px": shared,
                    "centroid_distance": context.scale.length(distance_px),
                    "overlap_px": int(overlap[a, b]) if overlap is not None else 0,
                    "boundary_share_a": float(contact_a_px / boundary_a) if boundary_a else np.nan,
                    "boundary_share_b": float(contact_b_px / boundary_b) if boundary_b else np.nan,
                    # Accepted handoff events are not present in the
                    # image-only context. The explicit false column is
                    # retained so a later join can flag, never drop, them.
                    "handoff_coincident": False,
                }
            )
    return rows


@measurement(
    name="contacts",
    description="Identity pairs sharing a boundary in each frame and over the recording",
    requires=("labels",),
    defaults=DEFAULTS,
    produces=PRODUCES,
    writes=WRITES,
)
def measure(context: MeasurementContext) -> dict[str, pd.DataFrame]:
    params = {**DEFAULTS, **context.module_params("contacts")}
    configured = params["dilation_px"]
    dilations = [int(value) for value in configured] if isinstance(configured, (list, tuple)) else [int(configured)]
    if any(value < 1 for value in dilations):
        raise ValueError("contacts dilation_px must be one or more positive integers")
    minimum = int(params["min_shared_boundary_px"])
    pieces = pieces_of(context)
    with_unclaimed = bool(params["include_unclaimed"]) and context.unclaimed is not None

    def one_frame(frame_index: int) -> list[dict]:
        first, last = np.searchsorted(pieces.frame, (frame_index, frame_index + 1))
        frame = np.asarray(context.labels[frame_index])
        identities = pieces.label[first:last]
        own = slice(pieces.start[first], pieces.start[last - 1] + pieces.count[last - 1]) if last > first \
            else slice(0, 0)
        spots = [(identities, pieces.y[own], pieces.x[own],
                  np.repeat(np.arange(last - first), pieces.count[first:last]), frame)]
        if with_unclaimed:
            loose = context.unclaimed[frame_index] > 0
            y, x = np.nonzero(loose)
            spots.append((np.zeros(1, dtype=np.int64), y, x, np.zeros(len(y), dtype=np.int64), loose))
        return _touching(frame_index, frame, spots, dilations, minimum, context)

    rows = [row for part in in_threads(one_frame, range(context.n_frames)) for row in part]

    columns = [
        "identity_a", "identity_b", "frame_index", "hours", "dilation_px",
        "shared_boundary_px", "centroid_distance", "overlap_px",
        "boundary_share_a", "boundary_share_b", "handoff_coincident",
    ]
    contacts_frame = pd.DataFrame(rows, columns=columns)
    summary_rows: list[dict] = []
    if not contacts_frame.empty:
        keys = contacts_frame[["identity_a", "identity_b", "dilation_px"]].to_numpy()
        order = np.lexsort(keys.T[::-1])
        frame_of, hour_of, shared_of, overlap_of = (
            contacts_frame[name].to_numpy()[order]
            for name in ("frame_index", "hours", "shared_boundary_px", "overlap_px"))
        keys = keys[order]
        edges = np.flatnonzero(np.any(keys[1:] != keys[:-1], axis=1)) + 1
        for low, high in zip([0, *edges], [*edges, len(keys)]):
            frames = frame_of[low:high]
            seen = len(np.unique(frames))
            summary_rows.append(
                {
                    "identity_a": int(keys[low, 0]),
                    "identity_b": int(keys[low, 1]),
                    "dilation_px": int(keys[low, 2]),
                    "frames_in_contact": seen,
                    "hours_in_contact": context.scale.hours(seen),
                    "first_hour": float(hour_of[low:high].min()),
                    "last_hour": float(hour_of[low:high].max()),
                    "longest_bout_frames": _longest_run(frames),
                    "mean_shared_boundary_px": float(shared_of[low:high].mean()),
                    "overlap_px": int(overlap_of[low:high].sum()),
                    "handoff_coincident": False,
                }
            )
    contacts = pd.DataFrame(summary_rows, columns=[
        "identity_a", "identity_b", "dilation_px", "frames_in_contact",
        "hours_in_contact", "first_hour", "last_hour", "longest_bout_frames",
        "mean_shared_boundary_px", "overlap_px", "handoff_coincident",
    ])
    return {"contacts": contacts, "contacts_frame": contacts_frame}
