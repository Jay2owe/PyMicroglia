"""Frame-specific tracked-cell boundaries for display-only exports."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from ..cell_display import DEFAULT_GREY
from typing import Sequence

import numpy as np

from auto_organotypic.render.outlines import OutlineOverlay

from ..tracking.contract import sha256_of
from .._frame_reader import open_stack
from .._outlines import outer_boundaries
from ..measure.pieces import identities_in, in_threads

# The accepted review-video cycle from the mask tuning round.  These are
# positional identity colours, never biological categories.
ACCEPTED_COLOURS: tuple[tuple[int, int, int], ...] = (
    (255, 70, 70), (80, 210, 255), (110, 255, 100), (255, 210, 70),
    (220, 100, 255), (255, 145, 60), (80, 255, 210), (160, 160, 255),
    (255, 100, 190), (180, 255, 70), (90, 170, 255), (255, 180, 190),
)


def _palette(values: Sequence[Sequence[int]] | str) -> tuple[tuple[int, int, int], ...]:
    if isinstance(values, str):
        if values.strip().lower() != "accepted":
            raise ValueError("outline_colours must be 'accepted' or a list of RGB triples")
        return ACCEPTED_COLOURS
    colours = tuple(tuple(int(channel) for channel in colour) for colour in values)
    if not colours or any(len(colour) != 3 or any(
            channel < 0 or channel > 255 for channel in colour)
                          for colour in colours):
        raise ValueError("outline_colours must contain RGB triples from 0 to 255")
    return colours


def _present(labels):
    """``np.unique(labels)``, one frame at a time."""
    if isinstance(labels, np.ndarray) and labels.ndim < 3:
        return np.unique(labels)
    return np.unique(np.concatenate(in_threads(np.unique, labels)))


class _Edges:
    """The boundary of every frame of a movie, kept as its own pixels only."""

    def __init__(self, labels, width_px):
        self.shape, self.dtype, self.ndim = labels.shape, labels.dtype, 3

        def edge(index):
            values = outer_boundaries(labels[index], width_px=width_px).reshape(-1)
            place = np.flatnonzero(values)
            return place.astype(np.int32), values[place]

        self._frames = in_threads(edge, range(len(labels)))

    def __getitem__(self, index):
        out = np.zeros(self.shape[1] * self.shape[2], self.dtype)
        place, values = self._frames[index]
        out[place] = values
        return out.reshape(self.shape[1:])

    def __array__(self, dtype=None, copy=None):
        whole = np.stack([self[index] for index in range(self.shape[0])])
        return whole if dtype is None else whole.astype(dtype, copy=False)

    @property
    def pixels(self):
        return sum(len(place) for place, _ in self._frames)


class MovieOutlines(OutlineOverlay):
    """Auto-Organotypic's painter, given one frame of a movie at a time."""

    @staticmethod
    def _plane(values, frame_index, what):
        if isinstance(values, np.ndarray) or frame_index is None:
            return OutlineOverlay._plane(values, frame_index, what)
        if not 0 <= int(frame_index) < values.shape[0]:
            raise ValueError(f"outline frame_index={frame_index} is outside 0..{values.shape[0] - 1}")
        return values[int(frame_index)]

    def report(self):
        if isinstance(self.boundary, np.ndarray):
            return super().report()
        # The painter's own report, asked about one frame that holds every identity.
        summary = replace(self, labels=np.array([identities_in(self.labels)], self.labels.dtype),
                          boundary=np.zeros((1, 1), self.labels.dtype))
        return {**OutlineOverlay.report(summary), "shape": [int(n) for n in self.labels.shape],
                "boundary_pixels": int(self.boundary.pixels)}


def overlay(labels, *, width_px: int = 1, opacity: float = 1.0,
            colours: Sequence[Sequence[int]] | str = "accepted",
            frame_index: int | None = None, cell_filter=None,
            filter_grey_colour=DEFAULT_GREY) -> OutlineOverlay:
    """Resolve tracked labels into Auto-Organotypic's shared outline painter."""
    path = Path(labels)
    values = open_stack(path)
    from ..cell_display import resolve
    label_colours, receipt = resolve(cell_filter, _present(values), grey_colour=filter_grey_colour)
    if frame_index is not None:
        if values.ndim != 3 or not 0 <= int(frame_index) < values.shape[0]:
            raise ValueError("frame_index is outside the tracked label stack")
        values = values[int(frame_index)]
    alpha = float(opacity)
    if not 0 <= alpha <= 1:
        raise ValueError("outline_opacity must be between 0 and 1")
    palette = _palette(colours)
    extras = {}
    if receipt is not None:
        from inspect import signature
        if "label_colours" not in signature(OutlineOverlay).parameters:
            raise RuntimeError("Grey cell filters require an Auto-Organotypic renderer with per-identity colour overrides")
        extras = {"label_colours": label_colours, "label_colour_evidence": receipt}
    return MovieOutlines(
        labels=values,
        boundary=(outer_boundaries(values, width_px=width_px) if isinstance(values, np.ndarray)
                  else _Edges(values, width_px)),
        source=str(path),
        sha256=sha256_of(path),
        discovery="tracked identity labels supplied by PyMicroglia",
        colour=(0, 0, 0),
        width_px=int(width_px),
        opacity=alpha,
        colour_by_label=True,
        palette=palette,
        **extras,
    )
