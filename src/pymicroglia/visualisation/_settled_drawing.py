"""Save a finished figure without repeating work Matplotlib would throw away.

Saving walks the whole figure at least twice: once to learn its size with every
drawing call switched off, then again to draw it. Inside :func:`settled`, the
first walk makes no image pixels, colour images for the second are made ahead
in threads, an axis keeps its ticks until something they depend on changes, and
an SVG writes a mesh or collection of filled shapes in one go.
"""
import math
from contextlib import contextmanager

import matplotlib.image
import matplotlib.ticker
import numpy as np
from matplotlib.axis import XAxis, YAxis
from matplotlib.backends.backend_svg import RendererSVG
from matplotlib.image import AxesImage
from matplotlib.path import Path
from matplotlib.transforms import Affine2D, Bbox, TransformedBbox

from ..measure.pieces import THREADS, in_threads
from ._late_images import LateImage

AHEAD = 4 * THREADS
#: The most finished pixels made ahead together, unless one image alone has more.
PIXELS_AHEAD = 16_000_000


@contextmanager
def settled(figure):
    """Speed up saves of a figure that nothing changes until this block ends."""
    changed = []

    def replace(artist, name, function):
        setattr(artist, name, function)
        changed.append((artist, name))

    # Asking the figure for every artist would make axes create ticks they never use.
    images = [image for axes in figure.axes for image in axes.images if type(image) in (AxesImage, LateImage)]
    prepared = _Images(images)
    for image in images:
        replace(image, "make_image", prepared.maker(image))
    ticks = _Ticks()
    for axes in figure.axes:
        for axis in (axes.xaxis, axes.yaxis) if axes.name == "rectilinear" else ():
            if type(axis) in (XAxis, YAxis) and "_update_ticks" not in vars(axis):
                replace(axis, "_update_ticks", ticks.updater(axis))
    RendererSVG.draw_path_collection = _draw_path_collection
    matplotlib.image.composite_images = _merged
    try:
        yield
    finally:
        RendererSVG.draw_path_collection = _one_at_a_time
        matplotlib.image.composite_images = _all_then_merged
        for artist, name in changed:
            vars(artist).pop(name, None)


def _only_measuring(renderer):
    """Whether Matplotlib has swapped this renderer's drawing calls for empty ones."""
    return not hasattr(renderer.draw_image, "__self__")


def place(image):
    """Where an image falls on the page and what cuts it off."""
    left, right, bottom, top = image.get_extent()
    corners = image.get_transform().transform([(left, bottom), (right, bottom), (left, top)])
    return corners.tolist(), (image.get_clip_box() or image.axes.bbox).bounds


def _pixels(image, magnification):
    """About how many pixels the finished image has."""
    (corner, right, up), (left, bottom, width, height) = place(image)
    x, y = [corner[0], right[0], up[0], right[0] + up[0] - corner[0]], [corner[1], right[1], up[1], right[1] + up[1] - corner[1]]
    across = min(max(x), left + width) - max(min(x), left)
    down = min(max(y), bottom + height) - max(min(y), bottom)
    return max(0, across) * max(0, down) * magnification ** 2


_all_then_merged = matplotlib.image.composite_images


def _finished_box(image, magnification):
    """Where Matplotlib will put an image's finished pixels, or None if it will make none."""
    left, right, bottom, top = image.get_extent()
    clip = (image.get_clip_box() or image.axes.bbox) if image.get_clip_on() else image.figure.bbox
    seen = Bbox.intersection(TransformedBbox(Bbox([[left, bottom], [right, top]]), image.get_transform()), clip)
    if seen is None or not seen.width or not seen.height:
        return None
    wide, high = seen.width * magnification, seen.height * magnification
    x, y = seen.x0 * magnification, seen.y0 * magnification
    return Bbox([[x, y], [x + math.ceil(wide), y + math.ceil(high)]])


def _merged(images, renderer, magnification=1.0):
    """Matplotlib's ``composite_images``, keeping no image after it has been painted."""
    if _only_measuring(renderer) or not all(type(one) in (AxesImage, LateImage) for one in images):
        return _all_then_merged(images, renderer, magnification)
    boxes = [_finished_box(one, magnification) for one in images]
    if not any(boxes):
        return _all_then_merged(images, renderer, magnification)
    whole = Bbox.union([box for box in boxes if box is not None])
    output = np.zeros((int(whole.height), int(whole.width), 4), dtype=np.uint8)
    for image, box in zip(images, boxes):
        data, x, y, _ = image.make_image(renderer, magnification)
        if data is None and box is None:
            continue
        if data is None or box is None or [x * magnification, y * magnification, *data.shape[1::-1]] != [
                box.x0, box.y0, round(box.width), round(box.height)]:
            return _all_then_merged(images, renderer, magnification)
        matplotlib.image._image.resample(
            data, output, Affine2D().translate(x * magnification - whole.x0, y * magnification - whole.y0),
            matplotlib.image._image.NEAREST, resample=False, alpha=image._get_scalar_alpha())
    return output, whole.x0 / magnification, whole.y0 / magnification


class _Images:
    def __init__(self, images):
        # Images with a colour scale share it, and drawing one briefly changes it.
        self.coloured = {image: None for image in images if image._A is not None and image._A.ndim == 3}
        self.request, self.ready, self.waiting = None, {}, {}

    def _batch(self, image, magnification):
        """This image and those drawn after it, up to a number of images and of pixels."""
        # Axes are drawn one after another, so each has its own queue.
        waiting = self.waiting[image.axes]
        batch, room = {image: None}, PIXELS_AHEAD - _pixels(image, magnification)
        while len(batch) <= AHEAD and room > 0:
            one = next(waiting, None)
            if one is None:
                break
            if one.get_visible():
                batch[one] = None
                room -= _pixels(one, magnification)
        return batch

    def maker(self, image):
        plain = image.make_image

        def make_image(renderer, magnification=1.0, unsampled=False):
            if _only_measuring(renderer):
                if image._A.ndim == 2:
                    image.autoscale_None()
                return None, 0, 0, None
            if image not in self.coloured:
                return plain(renderer, magnification, unsampled)
            request = (renderer, magnification, unsampled)
            if self.request != request:
                order = sorted(self.coloured, key=lambda one: one.get_zorder())
                self.request, self.ready = request, {}
                self.waiting = {axes: iter([one for one in order if one.axes is axes])
                                for axes in {one.axes: None for one in order}}
            if image not in self.ready:
                batch = self._batch(image, magnification)
                places = [place(one) for one in batch]
                made = in_threads(lambda one: type(one).make_image(one, *request), batch)
                self.ready.update(zip(batch, zip(places, made)))
            before, made = self.ready.pop(image)
            # Axes drawn later may still move when their turn comes.
            return made if before == place(image) else plain(*request)

        return make_image


class _Ticks:
    def __init__(self):
        self.last = {}

    def updater(self, axis):
        plain, kept = axis._update_ticks, [None, None, None]

        def update_ticks():
            tickers = (axis.major, axis.minor)
            formatters = [ticker.formatter for ticker in tickers]
            if any(type(formatter).__module__ != matplotlib.ticker.__name__ for formatter in formatters):
                return plain()
            state = (*axis.get_view_interval(), *axis.get_data_interval(), axis.get_minpos(), *axis.axes.bbox.bounds,
                     axis.axes.figure.dpi, axis.get_scale(), *(id(part) for t in tickers for part in (t.locator, t.formatter)))
            if kept[0] != state:
                kept[:] = state, plain(), [getattr(formatter, "locs", None) for formatter in formatters]
            else:
                # Axes that share a scale share its formatter, which remembers the last axis it served.
                for formatter, places in zip(formatters, kept[2]):
                    if self.last.get(id(formatter)) is not axis and places is not None:
                        formatter.set_locs(places)
            for formatter in formatters:
                self.last[id(formatter)] = axis
            return list(kept[1])

        return update_ticks


_one_at_a_time = RendererSVG.draw_path_collection
MANY = 200


def _draw_path_collection(self, gc, master_transform, paths, all_transforms, offsets, offset_trans, facecolors,
                          edgecolors, linewidths, linestyles, antialiaseds, urls, offset_position):
    """Matplotlib's own text for many different filled shapes that share one place on the page."""
    ordinary = (gc, master_transform, paths, all_transforms, offsets, offset_trans, facecolors, edgecolors,
                linewidths, linestyles, antialiaseds, urls, offset_position)
    writer = self.writer
    try:
        write, depth = writer._XMLWriter__write, len(writer._XMLWriter__tags)
        indent = writer._XMLWriter__indentation[:depth]
    except AttributeError:
        return _one_at_a_time(self, *ordinary)
    count = len(paths)
    if (count < MANY or len(all_transforms) or len(offsets) > 1 or any(style != linestyles[0] for style in linestyles) or not len(facecolors)
            or (len(edgecolors) and not len(linewidths)) or any(url is not None for url in urls)
            or gc.get_hatch() is not None or gc.get_sketch_params() is not None):
        return _one_at_a_time(self, *ordinary)
    # The same estimate Matplotlib makes before it writes shapes once and refers to them.
    length, uses = len(paths[0].vertices), self._iter_collection_uses_per_path(
        paths, all_transforms, offsets, facecolors, edgecolors)
    fills = np.asarray(facecolors, float)
    if length + 9 * uses + 3 < (length + 5) * uses or fills.shape[1] != 4 or not fills[:, 3].all():
        return _one_at_a_time(self, *ordinary)
    place = offset_trans.transform(offsets)[0] if len(offsets) else np.zeros(2)
    vertices = np.concatenate([path.vertices for path in paths])
    sizes = np.fromiter((len(path.vertices) for path in paths), int, count)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    codes = np.full(len(vertices), Path.LINETO, Path.code_type)
    codes[starts] = Path.MOVETO
    if any(path.codes is not None for path in paths):
        codes = np.concatenate([codes[start:start + size] if path.codes is None else path.codes
                                for path, start, size in zip(paths, starts, sizes)])
    if (not sizes.all() or not np.isfinite(vertices).all() or not np.isfinite(place).all()
            or (codes == Path.MOVETO).sum() != count or not (codes[starts] == Path.MOVETO).all()):
        return _one_at_a_time(self, *ordinary)
    transform = matplotlib.transforms.IdentityTransform() + master_transform
    if place.any():
        transform = transform.frozen()
        transform.translate(*place)
    whole = self._convert_path(Path(vertices, codes), self._make_flip_transform(transform), clip=False, simplify=False)
    shapes = whole.split("M")[1:]
    if len(shapes) != count:
        return _one_at_a_time(self, *ordinary)

    # A style depends only on the shape's own fill, edge and line width.
    every = np.arange(count)
    parts = [fills[every % len(fills)]]
    if len(edgecolors):
        edges = np.asarray(edgecolors, float)
        parts += [edges[every % len(edges)], np.asarray(linewidths, float)[every % len(linewidths), None]]
    _, first, which = np.unique(np.concatenate(parts, axis=1), axis=0, return_index=True, return_inverse=True)
    one = self.new_gc()
    one.copy_properties(gc)
    if not len(edgecolors):
        one.set_linewidth(0.0)
    if len(edgecolors) and len(linestyles):
        dashes = linestyles[0]
    clip = "".join(f' {name}="{value}"' for name, value in self._get_clip_attrs(one).items())
    ends = []
    for index in first:
        if len(edgecolors):
            edge = edgecolors[index % len(edgecolors)]
            one.set_linewidth(linewidths[index % len(linewidths)])
            if len(linestyles):
                one.set_dashes(*dashes)
            if len(edge) == 4 and edge[3] == 0.0:
                one.set_linewidth(0)
            else:
                one.set_foreground(edge)
        style = self._get_style(one, facecolors[index % len(facecolors)])
        ends.append(f'"{clip}' + (f' style="{style}"' if style else "") + "/>\n")
    one.restore()
    writer._XMLWriter__flush()
    head = f'{indent}<path d="M'
    write("".join([head + shape + ends[style] for shape, style in zip(shapes, which.ravel())]))
