"""A stack left on disk gives the pixels and digits of the same stack in memory."""
import numpy as np
import pytest
import tifffile

from pymicroglia._frame_reader import FileStack, MadeStack, ever, every_nth, held_open, mean_frame, mean_of_pixels, open_stack


@pytest.fixture(params=["<u2", ">u2", "<i4", "<f4"])
def pair(request, tmp_path):
    values = np.random.default_rng(3).integers(0, 900, (19, 23, 31)).astype(request.param)
    tifffile.imwrite(tmp_path / "stack.tif", values, byteorder=request.param[0], photometric="minisblack")
    return open_stack(tmp_path / "stack.tif"), values.astype(values.dtype.newbyteorder("="))


@pytest.mark.parametrize("key", [
    0, -1, np.int64(4), slice(None), slice(3, 9), slice(1, 18, 5), slice(9, 3), (2, 3), (2, 3, 4), (slice(2, 7), 4),
    (slice(None), slice(3, 9), slice(4, 12)), (5, slice(3, 9), slice(4, 12)), (5, slice(-4, None), slice(None, -2)),
    (5, slice(9, 3), slice(4, 12)), (5, slice(1, 20, 3), slice(4, 12)), [4, 1, 1], np.array([7, 0]),
    (np.array([3, 1, 3, -1]), np.array([0, 22, 5, 6]), np.array([30, 2, 2, 9])),
    (np.array([4, 1, 1]), slice(3, 9), slice(4, 12)), (np.array([2, -1]), slice(None), slice(None)),
    (slice(2, 5), np.array([1, 2]), np.array([3, 4])), np.s_[..., 3]])
def test_every_way_of_asking(pair, key):
    stack, values = pair
    assert isinstance(stack, FileStack)
    found = np.asarray(stack[key])
    assert found.shape == values[key].shape and found.dtype == values.dtype and np.array_equal(found, values[key])


def test_used_as_an_array(pair):
    stack, values = pair
    assert stack.shape == values.shape and stack.size == values.size and stack.nbytes == values.nbytes
    assert (stack.min(), stack.max(), stack.any()) == (values.min(), values.max(), values.any())
    assert np.array_equal(stack > 100, values > 100) and np.array_equal(stack.reshape(-1), values.reshape(-1))
    assert np.array_equal(ever(stack, lambda frame: frame > 800), (values > 800).any(axis=0))
    for step in (1, 7, 713, 5000):
        assert np.array_equal(every_nth(stack, step), values.reshape(-1)[::step])


def test_frames_cannot_be_changed(pair):
    with pytest.raises(ValueError):
        pair[0][0][0, 0] = 1


def test_other_layouts_are_loaded(tmp_path):
    tifffile.imwrite(tmp_path / "packed.tif", np.ones((4, 5, 6), np.uint16), compression="zlib")
    tifffile.imwrite(tmp_path / "flat.tif", np.ones((5, 6), np.uint16))
    assert isinstance(open_stack(tmp_path / "packed.tif"), np.ndarray)
    assert open_stack(tmp_path / "flat.tif").shape == (5, 6)


@pytest.mark.parametrize("frames", [1, 2, 16, 17, 33, 40])
def test_means_have_the_same_digits(frames):
    random = np.random.default_rng(frames)
    stack = random.gamma(2, 300, (frames, 40, 50)).astype(np.float32)
    less = random.gamma(2, 30, frames).astype(np.float32)
    at = np.flatnonzero(random.random(2000) > .4)
    assert np.array_equal(mean_frame(stack), stack.mean(0))
    assert np.array_equal(mean_frame(stack, less=less), (stack - less[:, None, None]).mean(0))
    assert np.array_equal(mean_of_pixels(stack, at), stack.reshape(frames, -1)[:, at].mean(1))


def test_a_made_stack_is_made_when_read():
    values = np.arange(60).reshape(3, 4, 5)
    made = MadeStack(values.shape, lambda index: values[index])
    for key in (1, slice(0, 2), slice(1, 9), (2, slice(1, 3), slice(0, 2))):
        assert np.array_equal(made[key], values[key])


def test_crops_of_many_frames_open_the_file_once(pair, monkeypatch):
    import builtins
    stack, values = pair
    opened, plain = [], builtins.open
    monkeypatch.setattr(builtins, "open", lambda *a, **k: opened.append(a) or plain(*a, **k))
    assert np.array_equal(stack[2:17, 3:9, 4:12], values[2:17, 3:9, 4:12])
    assert len(opened) == 1


def test_a_file_held_open_reads_the_same_and_is_let_go(pair):
    from pymicroglia.measure.pieces import in_threads
    stack, values = pair
    path = stack._path
    with held_open(stack, values, None):
        part = stack[2:9]
        for _ in range(2):
            assert np.array_equal(np.stack(in_threads(lambda i: stack[i], range(len(stack)))), values)
        assert np.array_equal(np.asarray(part), values[2:9]) and np.array_equal(np.asarray(stack), values)
        with open(path, "r+b") as file:
            file.truncate(path.stat().st_size // 2)
        with pytest.raises(ValueError, match="shorter"):
            np.asarray(stack)
    assert np.array_equal(part[0], values[2])
    path.unlink()


def test_values_of_a_file_are_read_once(pair, monkeypatch):
    from pymicroglia.measure.pieces import Pieces
    stack, values = pair
    pieces = Pieces((values % 5).astype(np.int32))
    first = pieces.values(stack)
    assert first.dtype == np.float64 and np.array_equal(first, pieces.values(values))
    first[:] = 0
    monkeypatch.setattr(FileStack, "_frame", None)
    assert np.array_equal(pieces.values(stack), pieces.values(values))
