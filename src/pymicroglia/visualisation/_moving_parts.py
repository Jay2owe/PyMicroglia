"""Redraw only the parts of a figure that change from one video frame to the next.

The picture is the one a whole redraw gives. Where a layout engine is used, its
own rounding between frames can move an antialiased line edge by a grey level.
The figure is drawn whole until its layout stops moving. From then on, each
changing area is put back to how it looked just before its first moving part was
drawn, and everything drawn there afterwards is drawn again in the same order.
"""
from __future__ import annotations

import numpy as np
from matplotlib.image import AxesImage
from matplotlib.transforms import IdentityTransform

from ._settled_drawing import place

#: Pixels around a moving part that are treated as changing with it.
MARGIN = 2
#: Movement, in pixels, that is only rounding.
STILL = 1e-9


def eight_bit(rgba: np.ndarray) -> np.ndarray:
    """Colours from 0 to 1 as the whole numbers a drawn image ends with, which are quicker to enlarge."""
    return (rgba * 255).astype(np.uint8)


class MovingParts:
    """Pictures of ``figure`` while only ``moving`` artists change.

    Moving artists may be images, lines, patches and text. Their axes, limits,
    visibility and order must stay as they are.
    """

    def __init__(self, figure, moving):
        self.figure, self.canvas = figure, figure.canvas
        self.moving = list(moving)
        from matplotlib.text import Text
        self.texts = [artist for artist in self.moving if isinstance(artist, Text)]
        self.room: dict[int, slice] = {}
        self.order = self.places = self.heights = self.groups = self.still = None

    def picture(self) -> np.ndarray:
        """The figure as it is now, as a new ``(height, width, 3)`` array."""
        if self.groups is not None:
            for text, at in zip(self.texts, self.text_at):
                text.set_position(at)
            if _close(self._text_heights(), self.heights) and self._text_fits():
                return self._patched()
        return self._whole()

    # ------------------------------------------------------------ whole draws
    def _whole(self):
        ready = self._areas() if self.order is not None else None
        before, places, heights = self.order, self.places, self.heights
        starts = {} if ready is None else {id(area["first"]): area for area in ready}
        self._draw(starts)
        self.places, self.heights = self._layout(), self._text_heights()
        whole = self._pixels()[..., :3].copy()
        self.groups = None
        if ready is not None and _close(places, self.places) and _close(heights, self.heights) and _same(before, self.order) \
                and self._legends_fit():
            self.text_at = [text.get_position() for text in self.texts]
            self.still = whole
            self._find_replays(ready)
            for artist in self.order:
                if type(artist) is AxesImage and "make_image" not in vars(artist):
                    artist.make_image = _Enlarged(artist)
            self.groups = ready
            return whole.copy()
        return whole

    def _draw(self, starts):
        """Draw everything, noting the order and how each area looked before its first part."""
        order, wrapped = [], []

        def watch(artist):
            draw = artist.draw

            def noted(renderer, *args, **kwargs):
                area = starts.get(id(artist))
                if area is not None:
                    pixels = self._pixels()
                    area["before"] = [pixels[rect].copy() for rect in area["rects"]]
                order.append(artist)
                return draw(renderer, *args, **kwargs)
            artist.draw = noted
            wrapped.append(artist)

        for artist in _leaves(self.figure):
            watch(artist)
        try:
            self.canvas.draw()
        finally:
            for artist in wrapped:
                del artist.draw
        self.order = order

    def _find_replays(self, areas):
        """Which artists drawn after an area's first moving part leave ink in it."""
        renderer = self.canvas.get_renderer()
        pixels = self._pixels()
        moving = {id(artist) for artist in self.moving}
        at = {id(artist): index for index, artist in enumerate(self.order)}
        for area in areas:
            area["replay"] = []
        for index, artist in enumerate(self.order):
            if id(artist) in moving:
                for area in areas:
                    if id(artist) in area["parts"]:
                        area["replay"].append(artist)
                continue
            later = [area for area in areas if at[id(area["first"])] < index]
            if later:
                pixels[...] = 0
                artist.draw(renderer)
                for area in later:
                    if any(pixels[rect].any() for rect in area["rects"]):
                        area["replay"].append(artist)

    # ---------------------------------------------------------- partial draws
    def _patched(self):
        renderer, pixels = self.canvas.get_renderer(), self._pixels()
        out = self.still.copy()
        for area in self.groups:
            for rect, before in zip(area["rects"], area["before"]):
                pixels[rect] = before
            for artist in area["replay"]:
                artist.draw(renderer)
            for rect in area["rects"]:
                out[rect] = pixels[rect][..., :3]
        return out

    # ------------------------------------------------------------------ areas
    def _areas(self):
        """Moving parts gathered into areas that do not touch each other."""
        at = {id(artist): index for index, artist in enumerate(self.order)}
        areas = []
        for artist in sorted((a for a in self.moving if id(a) in at), key=lambda a: at[id(a)]):
            new = dict(first=artist, parts={id(artist)}, rects=[self._rect(artist)])
            apart = []
            for area in areas:
                if any(_overlap(one, other) for one in area["rects"] for other in new["rects"]):
                    new = dict(first=min(area["first"], new["first"], key=lambda a: at[id(a)]),
                               parts=area["parts"] | new["parts"],
                               rects=area["rects"] + [r for r in new["rects"] if r not in area["rects"]])
                else:
                    apart.append(area)
            areas = [*apart, new]
        return areas

    def _rect(self, artist):
        """Rows and columns a moving part may touch: its axes, or room for a longer text."""
        if artist in self.texts:
            box = artist.get_window_extent(self.canvas.get_renderer())
            spare = max(20., .5 * box.width)
            x0, x1, y0, y1 = box.x0 - spare, box.x1 + spare, box.y0, box.y1
        else:
            box = artist.axes.bbox
            x0, x1, y0, y1 = box.x0, box.x1, box.y0, box.y1
        height, width = self._pixels().shape[:2]
        rows = slice(max(0, int(np.floor(height - y1)) - MARGIN), min(height, int(np.ceil(height - y0)) + MARGIN))
        columns = slice(max(0, int(np.floor(x0)) - MARGIN), min(width, int(np.ceil(x1)) + MARGIN))
        self.room[id(artist)] = columns
        return rows, columns

    def _text_heights(self):
        renderer = self.canvas.get_renderer()
        boxes = [text.get_window_extent(renderer) if text.get_text() else None for text in self.texts]
        self._boxes = boxes
        return [None if box is None else (box.y0, box.y1) for box in boxes]

    def _text_fits(self):
        width = self.still.shape[1]
        for text, box in zip(self.texts, self._boxes):
            if box is None:
                continue
            columns = self.room[id(text)]
            if box.x0 < columns.start + (MARGIN if columns.start else -np.inf) \
                    or box.x1 > columns.stop - (MARGIN if columns.stop < width else -np.inf):
                return False
        return True

    def _legends_fit(self):
        """Whether no legend can push the layout about.

        A legend may choose its corner again as lines move. One that is larger
        than its axes then changes the space the layout engine leaves.
        """
        if self.figure.get_layout_engine() is None:
            return True
        renderer = self.canvas.get_renderer()
        for axes in _all_axes(self.figure):
            legend = axes.get_legend()
            if legend is not None:
                box, room = legend.get_window_extent(renderer), axes.bbox
                if box.x0 < room.x0 or box.x1 > room.x1 or box.y0 < room.y0 or box.y1 > room.y1:
                    return False
        return True

    def _layout(self):
        return [tuple(axes.bbox.bounds) for axes in _all_axes(self.figure)]

    def _pixels(self):
        return np.asarray(self.canvas.buffer_rgba())


class _Enlarged:
    """``AxesImage.make_image`` for an image whose pixels are only repeated.

    Which source pixel each drawn pixel shows depends on where the image is, not
    on its values, so Matplotlib is asked once and the answer is kept until the
    image moves. Other images are made by Matplotlib every time.
    """

    def __init__(self, image):
        self.image, self.state, self.lookup, self.shown = image, None, None, None
        self.small = AxesImage(image.axes, cmap=image.cmap, norm=image.norm, interpolation="nearest", origin="lower",
                               resample=image.get_resample())
        self.small.set_transform(IdentityTransform())
        self.small.set_figure(image.axes.figure)
        self.small.set_clip_on(False)

    def __call__(self, renderer, magnification=1.0, unsampled=False):
        image, source = self.image, self.image._A
        request = (renderer, magnification, unsampled)
        state = (place(image), source.shape, source.dtype, image.get_interpolation(), image.origin, magnification, unsampled,
                 id(image.cmap), id(image.norm))
        if state != self.state:
            made = AxesImage.make_image(image, *request)
            self.shown = None
            self.state, self.lookup = state, self._learn(request, made)
            return made
        if self.lookup is None:
            return AxesImage.make_image(image, *request)
        rows, columns, rest = self.lookup
        if source is not self.shown:
            self.shown, self.drawn = source, self._enlarge(rows, columns)
        return self.drawn, *rest

    def _learn(self, request, made):
        """Rows and columns of the source behind each drawn pixel, once they are shown to give ``made``."""
        image, source = self.image, self.image._A
        height, width = source.shape[:2]
        edge = self.small.axes.figure.bbox
        if image.get_interpolation() != "nearest" or request[2] or made[0] is None or max(height, width) > 65_000 \
                or np.ndim(image.get_alpha()) or width > edge.width or height > edge.height:
            return None
        number = [np.broadcast_to(count, (height, width)) + 1 for count in np.ogrid[:height, :width]]
        found = []
        try:
            for one in number:
                image._A = np.dstack([one >> 8, one & 255, np.zeros_like(one)]).astype(np.uint8)
                drawn = AxesImage.make_image(image, *request)[0].astype(np.int64)
                found.append(drawn[..., 0] * 256 + drawn[..., 1] - 1)
        finally:
            image._A = source
        rows, columns = found[0][:, 0], found[1][0]
        if found[0].min() < 0 or found[1].min() < 0 or (found[0] != rows[:, None]).any() or (found[1] != columns).any():
            return None
        return (rows, columns, made[1:]) if np.array_equal(self._enlarge(rows, columns), made[0]) else None

    def _enlarge(self, rows, columns):
        # Four bytes are moved as one number, along the short side first.
        whole = np.ascontiguousarray(self._pixels()).view(np.uint32)[..., 0]
        return whole.take(columns, axis=1).take(rows, axis=0)[..., None].view(np.uint8)

    def _pixels(self):
        """The colour of every source pixel."""
        small, source = self.small, self.image._A
        height, width = source.shape[:2]
        small._A = source
        small.set_alpha(self.image.get_alpha())
        # Its public setter would also move the limits of the axes it borrows.
        small._extent = (0, width, 0, height)
        return small.make_image(None)[0]


def _close(one, other):
    """Whether two lists of positions agree but for rounding in the layout engine."""
    return len(one) == len(other) and all(
        a is b or (a is not None and b is not None and max(abs(x - y) for x, y in zip(a, b)) < STILL)
        for a, b in zip(one, other))


def _overlap(one, other):
    return all(a.start < b.stop and b.start < a.stop for a, b in zip(one, other))


def _same(one, other):
    return len(one) == len(other) and all(a is b for a, b in zip(one, other))


def _all_axes(parent):
    from matplotlib.axes import Axes
    for child in parent.get_children():
        if isinstance(child, Axes):
            yield child
            yield from _all_axes(child)


def _leaves(parent):
    """Every artist that is drawn as one piece, axes opened up into their parts."""
    from matplotlib.axes import Axes
    for child in parent.get_children():
        if isinstance(child, Axes):
            yield from _leaves(child)
        else:
            yield child
