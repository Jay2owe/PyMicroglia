"""The asymmetric least-squares baseline stays reachable; the default is Workbench's."""
import numpy as np
import pytest

import circadian_workbench as cw
from pymicroglia import workbench
from pymicroglia.figure_tables.cell_grid import DEFAULT_PREPROCESSING
from pymicroglia.figure_tables.cell_grid_inputs import process, recipe
from pymicroglia.measure.modules.rhythms import DEFAULTS
from pymicroglia.visualisation.cell_period_recipe import (
    LEGACY_CELL_PERIOD_RECIPE, resolve_cell_period_recipe)

WORKBENCH_DETREND = cw.call('normalize_config', config={}).data['period_detrend']


def test_chosen_baseline_matches_independent_reference_and_preserves_native_clock():
    Baseline = pytest.importorskip('pybaselines').Baseline
    hours = np.arange(0, 120, .53)
    raw = 100 + .2 * hours + 12 * np.cos(2 * np.pi * hours / 24)
    raw[55:58] += 30
    with workbench.analysis_session():
        result = workbench.detrend_trace(hours, raw, {'detrend': 'asymmetric_least_squares'})
    baseline, _ = Baseline(x_data=hours).asls(raw)
    np.testing.assert_allclose(result['baseline'], baseline, rtol=1e-7, atol=1e-6)
    np.testing.assert_allclose(result['values'], raw - baseline, rtol=1e-7, atol=1e-6)
    assert result['method'] == 'asymmetric_least_squares'
    assert len(result['values']) == len(hours)
    assert result['asls_smoothness'] == 1_000_000
    assert result['asls_asymmetry'] == .01


def test_defaults_are_workbench_and_the_legacy_recipe_restores_asls():
    assert DEFAULTS['detrend'] == DEFAULT_PREPROCESSING['detrend'] == WORKBENCH_DETREND
    assert 'detrend' not in resolve_cell_period_recipe(None)
    assert resolve_cell_period_recipe(LEGACY_CELL_PERIOD_RECIPE)['detrend'] == 'asymmetric_least_squares'
    assert resolve_cell_period_recipe({'detrend': 'robust_linear'})['detrend'] == 'robust_linear'
    assert workbench.detrend_settings({'detrend': 'none'})['detrend'] == 'none'
    assert workbench.detrend_settings({'detrend': 'robust_linear'})['detrend'] == 'robust_linear'


def test_default_preprocessing_keeps_gaps_and_matches_workbench():
    hours = np.arange(80) * .53
    raw = 100 + 12 * np.cos(2 * np.pi * hours / 24)
    raw[22] = np.nan
    with workbench.analysis_session():
        mean, residual, records = process(hours, raw, np.arange(80), recipe(DEFAULT_PREPROCESSING))
        native = workbench.cw.trace(hours, mean, settings={'bin_minutes': 31.8}).detrend(WORKBENCH_DETREND)
    np.testing.assert_allclose(residual, native.trace_data.values, rtol=1e-7, atol=1e-6, equal_nan=True)
    assert np.isnan(residual[[0, 21, 22, 23, 79]]).all()
    assert len(residual) == 80
    assert [r['action'] for r in records] == ([] if WORKBENCH_DETREND == 'none' else ['detrend'])


def test_trace_detrend_is_workbench_detrend():
    from pymicroglia import tracing
    hours = np.arange(0, 120, .5)
    raw = 100 + .2 * hours + 12 * np.cos(2 * np.pi * hours / 24)
    direct = cw.trace(hours, raw).detrend(WORKBENCH_DETREND).data['values']
    np.testing.assert_array_equal(tracing.detrend(raw, hours)[0], direct)
    chosen = {'period_detrend': 'asymmetric_least_squares'}
    np.testing.assert_array_equal(
        tracing.detrend(raw, hours, workbench_settings=chosen)[0],
        cw.trace(hours, raw).detrend('asymmetric_least_squares').data['values'])
    assert np.isfinite(tracing.detrend(raw, hours, 'cubic')).all()
