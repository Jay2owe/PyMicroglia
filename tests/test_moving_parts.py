"""Video frames drawn in parts are the pictures a whole redraw gives."""
import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

from pymicroglia.figure_tables import cell_cards as tables
from pymicroglia.visualisation import _moving_parts, cell_cards, follow


class Whole:
    """The redraw of everything, as the videos were first made."""

    def __init__(self, figure, moving):
        self.canvas = figure.canvas

    def picture(self):
        self.canvas.draw()
        return np.asarray(self.canvas.buffer_rgba())[..., :3].copy()


def both(monkeypatch, module, make):
    """Frames drawn each way, and how many whole draws the parts needed."""
    drawn = []
    whole = _moving_parts.MovingParts._whole
    monkeypatch.setattr(_moving_parts.MovingParts, "_whole", lambda self: drawn.append(1) or whole(self))
    parts = list(make())
    monkeypatch.setattr(module, "MovingParts", Whole)
    return list(make()), parts, len(drawn)


def recording(frames=20, cells=3):
    rng = np.random.default_rng(1)
    raw = rng.gamma(2, 90, (frames, 70, 90)).astype(np.float32)
    labels = np.zeros(raw.shape, np.uint16)
    for frame in range(frames):
        for cell in range(1, cells + 1):
            if frame in (5, 6) and cell == 2:
                continue
            y, x = 20 + frame + 8 * (cell == 3), 5 + 25 * cell + frame % 3
            labels[frame, y - 5:y + 5, x - 4:x + 4 + frame % 4] = cell
    return raw, labels


@pytest.mark.parametrize("options", ({}, {"show_mean": True, "reporter": "cd68"}, {"reporter": "bioluminescence"}))
@pytest.mark.parametrize("cells, width", ((1, 800), (2, 1280), (3, 1600)))
def test_cell_cards(monkeypatch, options, cells, width):
    raw, labels = recording(cells=cells)
    analysis = tables.analyse(raw, labels, identities=range(1, cells + 1), source_frame_offset=0, frame_interval_h=.5)
    before, after, whole = both(monkeypatch, cell_cards,
                                lambda: cell_cards.render_frames(analysis, frame_width_px=width, **options))
    assert len(before) == len(after) == len(raw)
    for one, other in zip(before, after):
        # The layout engine settles only to rounding, which can tip a line edge.
        apart = np.abs(one.astype(int) - other)
        assert apart.max() <= 2 and np.count_nonzero(apart.any(axis=2)) < 200
    assert whole < len(raw)


def test_a_layout_that_keeps_moving_is_always_drawn_whole(monkeypatch):
    # The legend is wider than its panel, so its corner decides the layout.
    raw, labels = recording(cells=3)
    analysis = tables.analyse(raw, labels, identities=[1, 2, 3], source_frame_offset=0, frame_interval_h=.5)
    before, after, _ = both(monkeypatch, cell_cards, lambda: cell_cards.render_frames(analysis, frame_width_px=800))
    assert all(np.array_equal(one, other) for one, other in zip(before, after))


@pytest.mark.parametrize("field", (True, False))
@pytest.mark.parametrize("lut", ("grays", "dluc_purple"))
def test_followed_cell(monkeypatch, field, lut):
    rng = np.random.default_rng(2)
    side = 41
    frames = []
    for index in range(30):
        own, other = rng.random((2, side, side)) < .1
        caption = "" if index < 8 else "splits into cells 3 and 4, which then move apart along the vessel" if index < 14 else "leaves"
        frames.append(dict(picture=rng.random((side, side)), own=own, other=other, centre=(30. + index, 40. - index),
                           heading=f"Cell 7 · {index * 5.5:.1f} h · source frame {index * 50 + 1}", caption=caption,
                           missing=index % 7 == 0))
    view = rng.random((90, 110)) if field else None
    before, after, whole = both(monkeypatch, follow, lambda: follow.render_frames(
        iter(frames), field_view=view, window_px=side,
        options=dict(frame_px=480, cell_lut=lut)))
    for index, (one, other) in enumerate(zip(before, after)):
        assert np.array_equal(one, other), index
    assert whole < 12


def test_eight_bit_overlays_draw_the_same():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    rng = np.random.default_rng(4)
    drawn = []
    overlay = np.zeros((41, 41, 4))
    for colour, alpha in (("#0072B2", .35), ("#E69F00", 1), ("#009E73", .55), ("#7f7f7f", .55)):
        overlay[rng.random((41, 41)) < .2] = to_rgba(colour, alpha)
    for values in (overlay, _moving_parts.eight_bit(overlay)):
        figure = Figure(figsize=(4, 3))
        canvas = FigureCanvasAgg(figure)
        axes = figure.add_subplot()
        axes.imshow(rng.random((41, 41)) * 0 + np.arange(41), interpolation="nearest")
        axes.imshow(np.zeros((41, 41, 4)), interpolation="nearest").set_data(values)
        canvas.draw()
        drawn.append(np.asarray(canvas.buffer_rgba()).copy())
    assert np.array_equal(*drawn)


def test_pictures_do_not_share_memory(monkeypatch):
    raw, labels = recording(cells=1)
    analysis = tables.analyse(raw, labels, identities=[1], source_frame_offset=0, frame_interval_h=.5)
    pictures = list(cell_cards.render_frames(analysis, frame_width_px=640))
    assert not any(np.shares_memory(a, b) for a, b in zip(pictures, pictures[1:]))


@pytest.mark.parametrize("origin", ("upper", "lower"))
@pytest.mark.parametrize("interpolation", ("nearest", "bilinear"))
@pytest.mark.parametrize("shape,kind", (((23, 31), float), ((23, 31), np.uint16), ((40, 40, 3), np.uint8), ((40, 40, 4), np.uint8),
                                        ((9, 300, 4), float)))
def test_learned_enlargement_is_matplotlibs_own(shape, kind, interpolation, origin):
    from matplotlib import pyplot as plt
    from matplotlib.image import AxesImage
    from pymicroglia.visualisation._moving_parts import _Enlarged
    rng = np.random.default_rng(6)
    figure = plt.figure(figsize=(4, 3))
    axes = figure.add_axes([.11, .13, .71, .67])
    new = lambda: rng.random(shape) if kind is float else rng.integers(0, 256, shape).astype(kind)  # noqa: E731
    image = axes.imshow(new(), interpolation=interpolation, origin=origin, vmin=.2, vmax=200 if kind is np.uint16 else .7)
    axes.set_xlim(2.3, shape[1] - 4)
    limits = axes.axis()
    quick, renderer = _Enlarged(image), figure.canvas.get_renderer()
    for turn in range(8):
        image.set_data(new())
        if turn == 5:
            axes.set_xlim(1, shape[1] - 6.5)
            limits = axes.axis()
        expected, found = AxesImage.make_image(image, renderer), quick(renderer)
        assert np.array_equal(expected[0], found[0]) and expected[1:3] == found[1:3]
    assert (quick.lookup is not None) == (interpolation == "nearest") and axes.axis() == limits
    plt.close(figure)
