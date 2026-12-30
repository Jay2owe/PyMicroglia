"""A figure saved without the repeated work is the same file, byte for byte."""
import contextlib
import io
import re

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pytest
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator
from matplotlib.transforms import Affine2D

from pymicroglia.visualisation._settled_drawing import settled


def pictures():
    rng = np.random.default_rng(0)
    figure, axes = plt.subplots(2, 2, figsize=(6, 5))
    axes[0, 0].imshow(rng.random((40, 50)), cmap="magma")
    figure.colorbar(axes[0, 0].images[0], ax=axes[0, 0])
    for order in range(70):
        axes[0, 1].imshow(rng.random((20, 25, 4)), extent=(order, order + 30, order / 2, order / 2 + 20),
                          interpolation="bilinear", zorder=order % 5)
    axes[0, 1].set(xlim=(0, 100), ylim=(0, 60))
    axes[1, 0].imshow(rng.integers(0, 255, (30, 30, 3), dtype=np.uint8),
                      transform=Affine2D().skew_deg(20, 0) + axes[1, 0].transData)
    axes[1, 0].plot([0, 30], [0, 30], color="k", zorder=.5)
    axes[1, 1].imshow(rng.random((9, 9)), interpolation="none", alpha=.5)
    axes[1, 1].imshow(rng.random((9, 9, 3)), interpolation="nearest", visible=False)
    return figure


def shared_scales():
    figure, axes = plt.subplots(5, 2, sharex=True, figsize=(5, 9), gridspec_kw={"height_ratios": [1, 2, 3, 1, 2]})
    for index, one in enumerate(axes.flat):
        one.plot(np.arange(50) + 1e6, np.arange(50) * 10. ** (index - 5) + 1e5)
        one.set_ylabel("long name" * (index % 3))
    axes[0, 0].minorticks_on()
    figure.align_ylabels(axes[:, 0])
    return figure


def other_scales():
    figure = plt.figure(figsize=(8, 6))
    log = figure.add_subplot(221)
    log.loglog([1, 1e5], [1e-3, 10])
    log.xaxis.set_major_locator(LogLocator(10, numticks=4))
    named = figure.add_subplot(222)
    named.bar(["a", "b", "c"], [1, 2, 3])
    named.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f} h"))
    named.twinx().plot([0, 2], [5, 900])
    figure.add_subplot(223, projection="polar").plot([0, 3], [1, 2])
    figure.add_subplot(224, projection="3d").plot([0, 1], [1, 2], [3, 4])
    return figure


def saved(figure, form):
    stream = io.BytesIO()
    figure.savefig(stream, format=form, bbox_inches="tight", metadata={"Date": None} if form == "svg" else None)
    # A polar axis names its clip shape after a memory address, new on every run.
    return re.sub(rb'\bp[0-9a-f]{10}\b', b'clip', stream.getvalue()) if form == "svg" else stream.getvalue()


@pytest.mark.parametrize("draw", (pictures, shared_scales, other_scales))
def test_files_are_unchanged(draw, monkeypatch):
    monkeypatch.setitem(matplotlib.rcParams, "svg.hashsalt", "fixed")
    plain = draw()
    expected = [saved(plain, form) for form in ("svg", "png", "svg")]
    figure = draw()
    found = []
    for form in ("svg", "png", "svg"):
        with settled(figure):
            found.append(saved(figure, form))
    assert found == expected
    with settled(figure):
        assert [saved(figure, form) for form in ("svg", "png", "svg")][1:] == expected[1:]
    for axes in figure.axes:
        assert not any("_update_ticks" in vars(axis) for axis in (axes.xaxis, axes.yaxis))
        assert not any("make_image" in vars(image) for image in axes.images)
    plt.close("all")


def test_side_by_side_axes_make_their_pictures_in_turn(monkeypatch):
    from matplotlib.image import AxesImage
    from pymicroglia.visualisation import _settled_drawing
    figure, both = plt.subplots(1, 2)
    owner = {}
    for order in range(12):
        for side, axes in enumerate(both):
            owner[axes.imshow(np.zeros((4, 4, 3)), zorder=order)] = side
    made, plain = [], AxesImage.make_image
    monkeypatch.setattr(_settled_drawing, "AHEAD", 2)
    monkeypatch.setattr(AxesImage, "make_image", lambda self, *a, **k: made.append(owner[self]) or plain(self, *a, **k))
    with settled(figure):
        figure.savefig(io.BytesIO(), format="png")
    assert made == [0] * 12 + [1] * 12
    plt.close(figure)


def test_moving_an_axis_between_saves_moves_its_ticks():
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1])
    with settled(figure):
        saved(figure, "png")
        axes.set_xlim(0, 500)
        moved = saved(figure, "png")
    assert moved == saved(figure, "png")
    plt.close(figure)


def _mesh(axes):
    values = np.random.default_rng(2).normal(size=(21, 24))
    axes.pcolormesh(np.arange(25) * 1.7, np.arange(22) * 0.3, values, cmap="magma", rasterized=False)


def _mesh_with_edges(axes):
    axes.pcolormesh(np.arange(400.0).reshape(20, 20), edgecolors="w", linewidth=0.4, alpha=0.6, linestyle="--")


def _polygons(axes):
    from matplotlib.collections import PolyCollection
    generator = np.random.default_rng(5)
    shapes = [generator.random((3 + index % 4, 2)) for index in range(300)]
    colours = np.column_stack([generator.random((300, 3)), np.where(np.arange(300) % 3, 1.0, 0.5)])
    axes.add_collection(PolyCollection(shapes, facecolors=colours, edgecolors=["k", (0, 0, 0, 0)], linewidths=[1, 2.5]))


def _curves(axes):
    from matplotlib.collections import PathCollection
    from matplotlib.path import Path
    shapes = [Path.circle((index % 20, index // 20), 0.1 + index / 700) for index in range(300)]
    axes.add_collection(PathCollection(shapes, facecolors=["r", "b", "0.5"], edgecolors="none"))


def _unfilled(axes):
    from matplotlib.collections import PolyCollection
    shapes = [np.random.default_rng(index).random((4, 2)) for index in range(300)]
    axes.add_collection(PolyCollection(shapes, facecolors="none", edgecolors="k"))


@pytest.mark.parametrize("draw,together", [(_mesh, True), (_mesh_with_edges, True), (_polygons, True),
                                           (_curves, True), (_unfilled, False)])
def test_shapes_written_together_are_the_same_text(monkeypatch, draw, together):
    from matplotlib.backends.backend_svg import RendererSVG
    from pymicroglia.visualisation import _settled_drawing
    monkeypatch.setitem(plt.rcParams, "svg.hashsalt", "same")
    alone = []
    plain = _settled_drawing._one_at_a_time
    monkeypatch.setattr(RendererSVG, "draw_path_collection", plain)
    monkeypatch.setattr(_settled_drawing, "_one_at_a_time", lambda self, *a: alone.append(len(a[2])) or plain(self, *a))

    def saved(quick):
        figure, axes = plt.subplots()
        draw(axes)
        axes.plot([0, 1], [0, 1], zorder=9)
        page = io.StringIO()
        with _settled_drawing.settled(figure) if quick else contextlib.nullcontext():
            figure.savefig(page, format="svg", metadata={"Date": None})
        plt.close(figure)
        return page.getvalue()

    expected = saved(False)
    alone.clear()
    assert saved(True) == expected
    assert (not any(size > 200 for size in alone)) == together
    assert RendererSVG.draw_path_collection is not _settled_drawing._draw_path_collection
