"""The default reporter trace is background-removed total light in the grown outline, averaged in time."""

import numpy as np

from pymicroglia.measure.context import MeasurementContext, Scale
from pymicroglia.measure.defaults import MICROGLIA_METRICS
from pymicroglia.measure.modules.expanded_intensity import measure as measure_grown
from pymicroglia.measure.modules.intensity import measure
from pymicroglia.measure.signal import DEFAULT_REPORTER_METRIC


def test_default_total_preserves_expanding_cell_and_does_not_bridge_missing_mask():
    labels = np.zeros((7, 40, 40), dtype=np.uint16)
    raw = np.full((7, 40, 40), 5.0)
    for frame, area in ((0, 1), (1, 2), (2, 3), (4, 4), (5, 5), (6, 6)):
        labels[frame, 18, 18:18 + area] = 1
        raw[frame, 18, 18:18 + area] = 10.0
    context = MeasurementContext(
        stem="test", labels=labels, raw=raw,
        scale=Scale(30.0), identities=[1],
    )
    cells = measure(context)["intensity"].merge(
        measure_grown(context)["expanded_intensity"], on=["identity", "frame_index"])
    assert DEFAULT_REPORTER_METRIC == "corrected_expanded_integrated_density_mean3"
    assert DEFAULT_REPORTER_METRIC in MICROGLIA_METRICS
    np.testing.assert_allclose(cells.signal_mean, [10.] * 6)
    np.testing.assert_allclose(cells.integrated_density, [10., 20., 30., 40., 50., 60.])
    np.testing.assert_allclose(
        cells.integrated_density_mean3,
        [np.nan, 20., np.nan, np.nan, 50., np.nan], equal_nan=True,
    )
    np.testing.assert_allclose(cells.corrected_integrated_density, [5., 10., 15., 20., 25., 30.])
    # Growing the outline over plain background adds no light.
    np.testing.assert_allclose(cells.corrected_expanded_integrated_density, [5., 10., 15., 20., 25., 30.])
    np.testing.assert_allclose(
        cells[DEFAULT_REPORTER_METRIC],
        [np.nan, 10., np.nan, np.nan, 25., np.nan], equal_nan=True,
    )
