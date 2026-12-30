"""The brightness range worked out frame by frame is NumPy's, digit for digit."""
import numpy as np
import pytest

from pymicroglia import _frame_percentiles as module
from pymicroglia._frame_percentiles import SomeFrames, frame_percentiles


@pytest.mark.parametrize("seed", range(12))
def test_same_digits_as_the_whole_stack(seed):
    random = np.random.default_rng(seed)
    stack = random.gamma(1 + seed % 3, 50, (int(random.integers(1, 30)), 17, 23))
    if seed % 4 == 1:
        stack = np.round(stack)                      # many equal values
    if seed % 4 == 2:
        stack = np.maximum(stack - 80, 0)            # many zeros, as after background removal
    asked = [(2., 99.5), (18., 99.), (0., 100.), (50., 50.)][seed % 4]
    found, kept = frame_percentiles(lambda i: stack[i].copy(), len(stack), asked, keep=[0, len(stack) - 1])
    assert found == list(np.percentile(stack, asked))
    assert all(np.array_equal(kept[i], stack[i]) for i in (0, len(stack) - 1))


def test_a_misleading_first_look_still_gives_the_right_answer():
    stack = np.zeros((40, 10, 10))
    looked = np.unique(np.linspace(0, 39, module.FIRST_LOOK).round().astype(int))
    others = np.setdiff1d(np.arange(40), looked)
    stack[others] = np.random.default_rng(1).normal(500, 40, (len(others), 10, 10))
    found, _ = frame_percentiles(lambda i: stack[i], 40, (2., 99.5))
    assert found == list(np.percentile(stack, (2., 99.5)))


def test_missing_pixels_leave_no_range():
    stack = np.ones((20, 5, 5))
    stack[7, 2, 2] = np.nan
    assert np.isnan(frame_percentiles(lambda i: stack[i], 20, (2., 99.))[0]).all()


def test_only_the_named_frames_can_be_read():
    few = SomeFrames(5, {3: "three"})
    assert len(few) == 5 and few[3] == "three"
    with pytest.raises(KeyError):
        few[2]
