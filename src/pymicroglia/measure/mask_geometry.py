"""Lossless pixels, centres and contours of existing cell masks."""
from __future__ import annotations

import numpy as np

from .pieces import in_threads

METHOD_VERSION = "2026-09-28-saved-mask-geometry-v1"


def mask_rows(mask: np.ndarray, *, left: int = 0, top: int = 0) -> list[int]:
    """Flatten occupied runs as y, inclusive x start, exclusive x end."""
    filled = np.pad(np.asarray(mask).astype(bool), ((0, 0), (1, 1)))
    y, start = np.nonzero(filled[:, 1:] & ~filled[:, :-1])
    _, stop = np.nonzero(filled[:, :-1] & ~filled[:, 1:])
    return np.column_stack((y + top, start + left, stop + left)).reshape(-1).tolist()


def _corners(points: np.ndarray) -> np.ndarray:
    """Remove only exactly collinear vertices, preserving the outline."""
    if len(points) < 4:
        return points
    closed = np.array_equal(points[0], points[-1])
    body = points[:-1] if closed else points
    before = body - np.roll(body, 1, axis=0)
    after = np.roll(body, -1, axis=0) - body
    keep = (before[:, 0] * after[:, 1] != before[:, 1] * after[:, 0])
    keep |= np.sum(before * after, axis=1) < 0
    if not closed:
        keep[0] = keep[-1] = True
    result = body[keep]
    return np.vstack((result, result[:1])) if closed else result


def observation(yy: np.ndarray, xx: np.ndarray) -> dict:
    """Encode all pixels of one saved identity in one observed frame."""
    from skimage.measure import find_contours

    left, top = int(xx.min()), int(yy.min())
    right, bottom = int(xx.max()) + 1, int(yy.max()) + 1
    crop = np.zeros((bottom - top, right - left), bool)
    crop[yy - top, xx - left] = True
    centre = [float(xx.mean()) + .5, float(yy.mean()) + .5]
    # Record integer rounding once; Python and JavaScript have different ties.
    anchor = [int(np.floor(xx.mean() + .5)), int(np.floor(yy.mean() + .5))]
    contours = []
    for path in find_contours(np.pad(crop, 1), .5, fully_connected="high"):
        xy = np.column_stack((path[:, 1] + left - .5, path[:, 0] + top - .5))
        contours.append(_corners(xy).tolist())
    return {"centre": centre, "anchor": anchor, "bounds": [left, top, right, bottom],
            "runs": mask_rows(crop, left=left, top=top), "contours": contours}


def observations(cells) -> list[dict]:
    """:func:`observation` of every cell of a movie, in the order of its ``Pieces``."""
    if not cells.size:
        return []
    ends = np.cumsum(cells.count)
    fresh = np.ones(len(cells.x), bool)
    fresh[1:] = (cells.x[1:] != cells.x[:-1] + 1) | (cells.y[1:] != cells.y[:-1])
    fresh[cells.start] = True
    begin = np.flatnonzero(fresh)
    last = np.append(begin[1:], len(fresh)) - 1
    runs = np.column_stack((cells.y[begin], cells.x[begin], cells.x[last] + 1)).reshape(-1).tolist()
    run_ends = (3 * np.searchsorted(begin, ends)).tolist()
    centre = np.column_stack((cells.centre_x, cells.centre_y)) + .5
    contours: list[list] = [[] for _ in range(cells.size)]
    for owners, paths in in_threads(_sheet_contours, cells.sheets(1)):
        for owner, path in zip(owners, paths):
            contours[owner].append(path)
    return [{"centre": middle, "anchor": anchor, "bounds": bounds, "runs": runs[low:high], "contours": paths}
            for middle, anchor, bounds, low, high, paths in zip(
                centre.tolist(), np.floor(centre).astype(np.int64).tolist(),
                np.column_stack((cells.x0, cells.y0, cells.x1, cells.y1)).tolist(),
                [0, *run_ends[:-1]], run_ends, contours)]


def _sheet_contours(sheet):
    """Which cell each contour on a sheet belongs to, and its corners.

    Tiles lie one below another, so contours come out cell by cell in the order
    each cell alone would give.
    """
    from skimage.measure import find_contours

    sheet.place()
    paths = find_contours(sheet.image(), .5, fully_connected="high")
    count = np.array([len(path) for path in paths])
    points = np.concatenate(paths)
    ends = np.cumsum(count)
    first, last = ends - count, ends - 1
    tile = np.searchsorted(sheet.first, points[first, 0], side="right") - 1
    cells = sheet.pieces
    owner = sheet.chosen[tile]
    xy = np.column_stack((points[:, 1] + np.repeat(cells.x0[owner], count) - .5,
                          points[:, 0] + np.repeat(cells.y0[owner] - sheet.first[tile], count) - .5))
    # A cell inside its empty margin always has closed contours: the last point
    # repeats the first, so the neighbours of the ends lie across that seam.
    before, after = np.empty_like(xy), np.empty_like(xy)
    before[1:], after[:-1] = xy[1:] - xy[:-1], xy[1:] - xy[:-1]
    before[first] = xy[first] - xy[last - 1]
    keep = before[:, 0] * after[:, 1] != before[:, 1] * after[:, 0]
    keep |= np.sum(before * after, axis=1) < 0
    keep[last] = False
    kept = np.cumsum(np.add.reduceat(keep, first, dtype=np.int64)).tolist()
    corners = xy[keep].tolist()
    paths = [corners[low:high] for low, high in zip([0, *kept[:-1]], kept)]
    for path in paths:
        path.append(list(path[0]))
    return owner.tolist(), paths


def crop_size(observations: list[dict | None], *, margin: int = 10) -> int:
    """One native-pixel crop size which contains every observed mask."""
    reach = 10
    for item in observations:
        if item is None:
            continue
        x, y = item["anchor"]
        x0, y0, x1, y1 = item["bounds"]
        reach = max(reach, x - x0, x1 - x - 1, y - y0, y1 - y - 1)
    return int(2 * (reach + margin) + 1)


def open_outlines(rgb: np.ndarray, colour: tuple[int, int, int], *, tolerance: int = 60,
                  min_pixels: int = 12) -> dict:
    """Check a rendered picture: every outline drawn in `colour` should be a closed loop.

    An outline drawn at native size and then enlarged with smoothing (a viewer, resize or video
    encoder) breaks into open dashes; one drawn after enlarging encloses its cell. Counts the
    connected outline pieces of at least `min_pixels` (8-connected, colour within `tolerance` summed
    over RGB) and how many enclose nothing. Returns {"closed", "open", "open_fraction"}. A good
    picture has open == 0 and closed equal to the number of cells drawn in that colour (smoothing
    can also wash a line out of the colour range, which shows as fewer closed outlines).
    """
    from scipy import ndimage as ndi
    line = np.abs(rgb[..., :3].astype(int) - np.asarray(colour)).sum(-1) < tolerance
    pieces, _ = ndi.label(line, structure=np.ones((3, 3)))
    closed = opened = 0
    for index, box in enumerate(ndi.find_objects(pieces), 1):
        piece = pieces[box] == index
        if piece.sum() < min_pixels:
            continue
        if ndi.binary_fill_holes(piece).sum() > piece.sum():
            closed += 1
        else:
            opened += 1
    total = closed + opened
    return {"closed": closed, "open": opened, "open_fraction": opened / total if total else 0.0}
