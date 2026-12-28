"""A period is named by the circadian band, not by how wide the search was."""
import numpy as np
import pandas as pd
import pytest

from pymicroglia import workbench
from pymicroglia.figure_tables.cycle_repeatability import _period_class
from pymicroglia.measure.context import MeasurementContext, Scale
from pymicroglia.measure.modules import rhythms


def classes(**settings):
    hours = np.arange(0, 240, .5)
    frame = pd.concat([pd.DataFrame({
        "identity": identity, "frame_index": np.arange(hours.size), "hours": hours,
        "corrected_mean": 100 + 10 * np.cos(2 * np.pi * hours / period)
        + np.random.default_rng(identity).normal(0, .5, hours.size)})
        for identity, period in ((1, 8.), (2, 24.), (3, 40.))], ignore_index=True)
    empty = np.zeros((2, 4, 4), np.uint16)
    context = MeasurementContext("cells", empty, empty, Scale(30.), identities=[1, 2, 3], params={
        "rhythms": {"metrics": ["corrected_mean"], "period_search_hours": [2., 48.],
                    "null_surrogates_per_cell": 0, **settings}})
    table = rhythms.derive(frame, context)["rhythms"].sort_values("identity")
    np.testing.assert_allclose(table.best_period_hours, [8, 24, 40], rtol=.03)
    return table.best_period_class.tolist()


def test_a_wide_search_keeps_the_standard_circadian_band():
    assert workbench.CIRCADIAN_BAND_HOURS == (18., 30.)
    assert classes() == ["ultradian", "circadian-like", "infradian"]


def test_a_chosen_band_is_used():
    assert classes(circadian_band_hours=[6., 26.]) == ["circadian-like", "circadian-like", "infradian"]


@pytest.mark.parametrize("band,expected", [
    (None, ["ultradian", "circadian-like", "infradian", "unknown"]),
    ([6., 45.], ["circadian-like"] * 3 + ["unknown"])])
def test_cycle_repeatability_uses_the_same_band(band, expected):
    named = _period_class(pd.Series([8., 24., 40., np.nan]),
                          {"circadian_band_hours": band, "period_search_hours": [2., 48.]})
    assert named.tolist() == expected
