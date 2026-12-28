"""Measuring with every module at once changes no module's numbers.

Modules of one run read the same table of cell pixels. This catches one of them
writing into it, which would move the numbers of whichever module came next.
"""
import numpy as np
import pandas as pd
import pytest

from pymicroglia.measure import declare, modules
from pymicroglia.measure.pieces import pieces_of, shared
from tests.measure_stubs import movie


def recording():
    """Every optional input, and whole-number light that is uneven inside each cell."""
    made = movie()
    made.raw = np.rint(made.raw + 40 * np.random.default_rng(1).random(made.raw.shape)).astype(np.uint16)
    return made


def test_modules_run_together_match_modules_run_alone():
    modules.load()
    names = [module.name for module in declare.list_modules() if module.name in modules.MODULE_NAMES]
    assert len(names) == 16
    together = recording()
    with shared(together):
        for name in [*names, *reversed(names)]:
            measure = declare.get_module(name).measure
            alone, after = measure(recording()), measure(together)
            assert alone.keys() == after.keys()
            for table in alone:
                if isinstance(alone[table], pd.DataFrame):
                    pd.testing.assert_frame_equal(after[table], alone[table], obj=f"{name}: {table}")
                else:
                    np.testing.assert_equal(after[table], alone[table], err_msg=f"{name}: {table}")


def test_shared_pixels_cannot_be_overwritten():
    pieces = pieces_of(recording())
    for name in ("y", "x", "count", "centre_y", "centre_x"):
        with pytest.raises(ValueError):
            getattr(pieces, name)[0] = 0
