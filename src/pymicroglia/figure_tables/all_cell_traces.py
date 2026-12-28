"""Prepare the full measured cell inventory and separate display and inference."""
from __future__ import annotations
import inspect,json,math
import numpy as np
import pandas as pd
from .. import workbench
from .._workbench.ahead import ahead
from ..measure.modules.rhythms import DEFAULTS as RHYTHM_DEFAULTS
from ..measure.signal import LIGHT_MEASURES, frame_column
from ..visualisation.labels import describe
from .radial import _selected_identities
from .prepared import PreparedViews
from .fft_component_grid import three_frame_mean, test_cell_components
from .cell_roi import cells_in_roi, roi_settings, roi_words
from .cell_grid_inputs import identities as selected_cells, frame_mean, recipe, recording_clock, native_cell


def parse_hours_per_tick(value):
    step=float(value)
    if not math.isfinite(step) or step<=0:
        raise ValueError('hour_ticks must be finite and positive')
    return step

def grid_shape(count: int, rows: int | None, columns: int | None) -> tuple[int, int]:
    """Square by default; one fixed dimension computes the other."""
    return workbench.cell_grid_shape(count, rows, columns)

def trace_data(frame: pd.DataFrame, metrics: list[str], identities: list[int], resolved: dict, view: str, normalization: str, normalization_config: dict, period_testing: bool=True, *, fft_component_test: bool=False, recording: str | None=None, component_surrogates: int=199, component_block_hours: float=4.0, component_seed: int=20260923, filtering: dict | None=None, preprocessing=None, progress=None, workers=1, population=None, stretch=None, sampling=None, _adjust=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit raw values; normalize independently for drawing, preserving gaps.

    ``population`` holds every cell of the recording. The slow-drift test learns
    from all of them even when ``identities`` draws a few.

    ``stretch`` keeps only each trace's most rhythmic stretch. The baseline is
    removed over the whole recording first, so the stretch does not get one of
    its own, and hours then count from the start of the stretch.

    ``sampling`` reads every trace at chosen timepoints before anything else is
    done to it; ``frame_index`` then counts readings, not frames.
    """
    if view not in {'raw', 'detrended'}:
        raise ValueError('trace_view must be raw or detrended')
    if normalization not in workbench.NORMALIZATION_METHODS:
        raise ValueError('trace_normalization must be one of ' + ', '.join(workbench.NORMALIZATION_METHODS))
    if not isinstance(period_testing, bool):
        raise ValueError('period_testing must be true or false')
    allowed = set(inspect.signature(workbench.normalize_trace).parameters) - {'hours', 'values', 'method', 'detrended'}
    if not isinstance(normalization_config, dict) or set(normalization_config) - allowed:
        raise ValueError('trace_normalization_config contains unknown Workbench normalization arguments')
    if resolved['method'] not in workbench.PERIOD_METHODS:
        raise ValueError('unknown fit_method: ' + resolved['method'])
    if not fft_component_test and resolved['significance_method'] not in workbench.RHYTHM_TESTS:
        raise ValueError('significance_method must provide significance')
    if fft_component_test and (resolved['method'] != 'fft_nlls' or resolved['multiple_testing'] != 'none' or resolved['detrend'] not in workbench.FFT_COMPONENT_DETRENDS):
        raise ValueError('FFT component testing requires fft_nlls, asymmetric least-squares or robust linear detrending, and no multiple-testing correction')
    if fft_component_test and (component_surrogates < 1 or component_block_hours <= 0):
        raise ValueError('component_surrogates and component_block_hours must be positive')
    if workers > 1 and len(identities) * len(metrics) > 1:
        from .trace_workers import parallel_traces
        points, evidence = parallel_traces(
            frame, metrics, identities, resolved, view, normalization, normalization_config,
            dict(period_testing=period_testing, fft_component_test=fft_component_test,
                 recording=recording, component_surrogates=component_surrogates,
                 component_block_hours=component_block_hours, component_seed=component_seed,
                 filtering=filtering, preprocessing=preprocessing, stretch=stretch, sampling=sampling), workers=workers, progress=progress)
        if period_testing and resolved['significance_method'] == workbench.DRIFT_TEST:
            evidence = _drift_evidence(evidence, frame if population is None else population, resolved, filtering)
        return points, _adjust_evidence(evidence, resolved, fft_component_test)
    if stretch is not None and resolved['significance_method'] == workbench.DRIFT_TEST and period_testing:
        raise ValueError("The slow-drift test learns from whole recordings; choose another test with best_stretch")
    if sampling is not None:
        if resolved['significance_method'] == workbench.DRIFT_TEST and period_testing:
            raise ValueError("The slow-drift test reads every frame; choose another test with timepoints")
        if period_testing and resolved['period_min_hours'] < 2 * sampling['every_hours']:
            raise ValueError(f"Readings every {sampling['every_hours']:g} h cannot show periods under "
                             f"{2 * sampling['every_hours']:g} h; raise period_min_hours or sample more often")
    if stretch is not None and stretch['test'] != 'none' and not period_testing:
        raise ValueError('best_stretch test needs period_testing=true')
    params = resolved['params']
    if sampling is not None:
        params = workbench.sampled_params(params, np.unique(frame.hours.to_numpy(float)), sampling)
    # Both options draw and fit the baseline-free values, so it is removed only once.
    ready = stretch is not None or sampling is not None
    points, tests = ([], [])
    def report(stage, identity, metric, completed_cells):
        if progress is not None:
            progress({'stage': stage, 'completed': len(tests),
                      'total': len(identities) * len(metrics),
                      'completed_cells': completed_cells, 'total_cells': len(identities),
                      'identity': int(identity), 'metric': metric})
    def values_of(cell, metric):
        """The raw trace, the trace that is fitted, and why filtering failed."""
        # An average is of single frames, unless a filter or frame mean was asked for.
        averaging = sampling is not None and sampling['method'] == 'average' and filtering is None and preprocessing is None
        column = frame_column(metric, cell) if averaging else metric
        raw = pd.to_numeric(cell[column], errors='coerce').to_numpy(float)
        if filtering is not None:
            return raw, *_filtered(cell.hours.to_numpy(float), raw, filtering)
        if preprocessing is not None:
            return raw, frame_mean(raw, cell.frame_index.to_numpy(int), preprocessing['mean_frames']), ''
        if metric == 'integrated_density' and not averaging:
            return raw, three_frame_mean(raw, cell.frame_index.to_numpy(int)), ''
        return raw, raw.copy(), ''

    def plain_fits():
        """Every fit the cells below will ask for, when it needs no answer from another."""
        methods = [resolved['method']]
        if not fft_component_test and resolved['significance_method'] != workbench.DRIFT_TEST:
            methods.append(resolved['significance_method'])
        for identity in identities:
            cell = frame.loc[frame.identity.eq(identity)].sort_values('frame_index', kind='stable')
            hours = cell.hours.to_numpy(float)
            for metric in metrics:
                filtered = values_of(cell, metric)[1]
                usable = np.isfinite(hours) & np.isfinite(filtered)
                if usable.sum() >= resolved['min_observations']:
                    for method in dict.fromkeys(methods):
                        yield 'estimate_one', (hours[usable], filtered[usable], params, method), {}

    def one_cell(cell_index, identity):
        cell = frame.loc[frame.identity.eq(identity)].sort_values('frame_index', kind='stable')
        for metric_index, metric in enumerate(metrics):
            report('fitting', identity, metric, cell_index)
            hours = cell.hours.to_numpy(float)
            raw, filtered, filter_error = values_of(cell, metric)
            usable = np.isfinite(hours) & np.isfinite(filtered)
            frames, chosen, whole = cell.frame_index.to_numpy(int), None, None
            if sampling is not None:
                read = workbench.sample_trace(hours, filtered, sampling)
                raw = workbench.sample_trace(hours, raw, sampling)['values']
                hours, filtered = read['hours'], read['values']
                frames, usable = np.arange(len(hours)), np.isfinite(filtered)
                whole = workbench.remove_baseline(hours, filtered, params)
            if stretch is not None:
                hours, raw, filtered, frames, whole, chosen = _best_stretch(
                    hours, raw, filtered, frames, usable, params, stretch, whole)
                usable = np.isfinite(hours) & np.isfinite(filtered)
            processed = np.full(len(raw), np.nan)
            display = np.full(len(raw), np.nan)
            reason = ''
            display_note = ''
            if filter_error:
                reason = 'filter_failed: ' + filter_error
            elif chosen is not None and not chosen['found']:
                reason = 'no best stretch: ' + chosen['reason']
            if usable.sum() >= 2:
                if view == 'detrended':
                    processed[usable] = whole[usable] if ready else np.asarray(
                        workbench.detrend_trace(hours[usable], filtered[usable], params)['values'], float)
                else:
                    processed[usable] = filtered[usable]
                if normalization == 'none':
                    display[usable] = processed[usable]
                elif normalization == 'minmax' and np.ptp(processed[usable]) == 0:
                    display[usable] = 0.0
                    display_note = 'flat trace: zero display fallback, not a Workbench normalization'
                else:
                    scaled = workbench.normalize_trace(hours[usable], processed[usable], normalization, detrended=view == 'detrended', **normalization_config)
                    display[usable] = np.asarray(scaled['values'], float)
            else:
                reason = reason or 'fewer than two observations'
                if usable.sum() == 1:
                    display[usable] = raw[usable] if normalization == 'none' else 0.0
                    display_note = 'single raw observation shown as a dot; detrending and normalization unavailable'
            for position, (hour, original, prepared, value) in enumerate(zip(hours, raw, processed, display)):
                points.append({'identity': identity, 'metric': metric, 'frame_index': frames[position], 'hours': hour, 'raw_value': original, 'filtered_value': filtered[position], 'processed_value': prepared, 'value': value})
            entry = {'identity': identity, 'metric': metric, 'observations': int(usable.sum()), 'estimation_method': resolved['method'], 'significance_method': 'fft_component' if fft_component_test else resolved['significance_method'], 'detrend': params['detrend'], 'trace_view': view, 'normalization': normalization, 'workbench_version': workbench.WORKBENCH_VERSION, 'applied_settings_json': json.dumps(params, default=str), 'estimate_status': 'not_tested', 'significance_status': 'not_tested', 'period_hours': np.nan, 'p_value': np.nan, 'q_value': np.nan, 'correction': resolved['multiple_testing'], 'alpha': resolved['rhythmic_alpha'], 'rhythm_status': 'unknown', 'reason': reason, 'display_note': display_note, 'period_testing': period_testing, 'cycles_observed': np.nan, 'supported_period': False, 'estimate_components_json': '[]', 'estimate_diagnostics_json': '{}', 'component_results_json': '[]', 'fft_selected_period_hours': np.nan, 'period_source_component': np.nan, 'alternate_fft_component': False, 'component_test_surrogates': component_surrogates if fft_component_test else np.nan, 'component_test_block_hours': component_block_hours if fft_component_test else np.nan}
            entry.update(phase_hours=np.nan, phase_units=None, phase_reference=None,
                         period_error_hours=np.nan, amplitude=np.nan)
            if stretch is not None:
                entry.update(_stretch_columns(chosen, stretch))
            if sampling is not None:
                entry['timepoints_json'] = json.dumps(sampling)
            # A stretch or a sampled trace has already lost its baseline.
            fitting, baseline = (whole, {'detrend': 'none'}) if ready else (filtered, {})
            entry['trace_filter_json'] = json.dumps(filtering) if filtering is not None else ''
            if not period_testing:
                entry['reason'] = 'period testing disabled'
            elif usable.sum() >= resolved['min_observations']:
                try:
                    estimate = workbench.estimate_one(hours[usable], fitting[usable], params, resolved['method'], **baseline)
                    entry.update({key: estimate.get(key) for key in
                                  ('phase_hours', 'phase_units', 'phase_reference',
                                   'period_error_hours', 'amplitude')})
                    if fft_component_test:
                        report('component_test', identity, metric, cell_index)
                        components = estimate.get('components') or []
                        if view == 'detrended' or ready:
                            detrended = whole[usable] if ready else processed[usable]
                        else:
                            detrended = np.asarray(workbench.detrend_trace(hours[usable], filtered[usable], params)['values'], float)
                        results, selected = test_cell_components(
                            hours[usable], detrended, frames[usable],
                            components, recording=recording, identity=int(identity),
                            seed=component_seed, surrogates=component_surrogates,
                            block_hours=component_block_hours, alpha=resolved['rhythmic_alpha'],
                            period_min_hours=resolved['period_min_hours'],
                            period_max_hours=resolved['period_max_hours'],
                            min_cycles=resolved['min_cycles'],
                        )
                        tested_components = [row for row in results if row['status'] == 'ok'
                                             and row['empirical_p_uncorrected'] is not None
                                             and resolved['period_min_hours'] <= row['period_hours'] <= resolved['period_max_hours']]
                        best_test = min(tested_components, key=lambda row: row['empirical_p_uncorrected']) if tested_components else None
                        source = selected or best_test
                        # A tested alternate component must carry its own phase,
                        # rather than the phase of the estimator's first choice.
                        component = next((c for c in components if source and
                                          np.isclose(c['period_hours'], source['period_hours'])), None)
                        entry.update(phase_hours=component.get('phase_hours') if component else np.nan,
                                     amplitude=component.get('amplitude') if component else np.nan,
                                     period_error_hours=component.get('period_error_hours') if component else np.nan)
                        entry.update(
                            period_hours=source['period_hours'] if source else np.nan,
                            fft_selected_period_hours=estimate.get('period_hours'),
                            estimate_status=estimate.get('status', 'failed'),
                            significance_status='ok' if tested_components else 'untestable',
                            p_value=source['empirical_p_uncorrected'] if source else np.nan,
                            rhythm_status='rhythmic' if selected else 'not rhythmic' if tested_components else 'unknown',
                            period_source_component=source['component'] if source else np.nan,
                            alternate_fft_component=bool(selected and not selected['selected_fft_component']),
                            component_results_json=json.dumps(results, default=str),
                            workbench_run_record_json=estimate.get('workbench_run_record_json', ''),
                            estimate_components_json=json.dumps(components, default=str),
                            estimate_diagnostics_json=json.dumps(estimate.get('diagnostics') or {}, default=str),
                        )
                    else:
                        significance = {} if resolved['significance_method'] == workbench.DRIFT_TEST else estimate if resolved['method'] == resolved['significance_method'] else workbench.estimate_one(hours[usable], fitting[usable], params, resolved['significance_method'], **baseline)
                        entry.update(period_hours=estimate.get('period_hours'), estimate_status=estimate.get('status', 'failed'), significance_status=significance.get('status', 'failed'), p_value=significance.get('p_value'), workbench_run_record_json=estimate.get('workbench_run_record_json', ''), significance_run_record_json=significance.get('workbench_run_record_json', ''), estimate_components_json=json.dumps(estimate.get('components') or [], default=str), estimate_diagnostics_json=json.dumps(estimate.get('diagnostics') or {}, default=str))
                    period = entry['period_hours']
                    span = float(hours[usable].max() - hours[usable].min())
                    entry['cycles_observed'] = span / float(period) if period is not None and np.isfinite(period) and (period > 0) else np.nan
                    entry['supported_period'] = entry['estimate_status'] == 'ok' and np.isfinite(entry['cycles_observed']) and (entry['cycles_observed'] >= resolved['min_cycles'])
                except ValueError as error:
                    entry['reason'] = str(error)
            elif not reason:
                entry['reason'] = 'below min_observations'
            if stretch is not None and stretch['test'] != 'none':
                _use_stretch_test(entry, chosen, resolved)
            tests.append(entry)
            report('testing', identity, metric,
                   cell_index + int(metric_index == len(metrics) - 1))
    # Someone watching progress is shown each fit as it is done.
    together = period_testing and not ready and progress is None and len(identities) * len(metrics) > 1
    with ahead(plain_fits() if together else ()):
        for cell_index, identity in enumerate(identities):
            one_cell(cell_index, identity)
    evidence = pd.DataFrame(tests)
    if _adjust:
        if period_testing and resolved['significance_method'] == workbench.DRIFT_TEST:
            evidence = _drift_evidence(evidence, frame if population is None else population, resolved, filtering)
        evidence = _adjust_evidence(evidence, resolved, fft_component_test)
    return (pd.DataFrame(points), evidence)


def _best_stretch(hours, raw, filtered, frames, usable, params, stretch, whole=None):
    """One trace cut to its most rhythmic stretch, with the detrended values that chose it."""
    ready = whole is not None
    whole = whole if ready else np.full(len(raw), np.nan)
    chosen = {'found': False, 'reason': 'fewer than three observations', 'p_value': None}
    if usable.sum() >= 3:
        if not ready:
            whole[usable] = np.asarray(workbench.detrend_trace(hours[usable], filtered[usable], params)['values'], float)
        chosen = workbench.best_stretch(hours[usable], whole[usable], stretch)
    if not chosen['found']:
        blank = np.full(len(raw), np.nan)
        return hours, raw, blank, frames, blank, chosen
    # Half a frame of slack, so rounding in the clock cannot drop the first frame or add one.
    slack = .5 * float(np.median(np.diff(hours[usable])))
    kept = (hours >= chosen['start_hours'] - slack) & (hours < chosen['end_hours'] - slack)
    return hours[kept] - chosen['start_hours'], raw[kept], filtered[kept], frames[kept], whole[kept], chosen


def _stretch_columns(chosen, stretch):
    return {'stretch_hours': stretch['hours'], 'stretch_start_hours': chosen.get('start_hours'),
            'stretch_end_hours': chosen.get('end_hours'), 'stretch_cosine_period_hours': chosen.get('period_hours'),
            'stretch_r_squared': chosen.get('r_squared'), 'stretch_present_fraction': chosen.get('present_fraction'),
            'stretch_p_value': chosen.get('p_value'), 'stretch_settings_json': json.dumps(stretch),
            'stretch_run_record_json': chosen.get('workbench_run_record_json', '')}


def _use_stretch_test(entry, chosen, resolved):
    """Let the test that allows for the search give the verdict; the period stays the estimator's."""
    p = chosen.get('p_value')
    entry.update(significance_method='best_stretch_' + json.loads(entry['stretch_settings_json'])['test'],
                 significance_status='untestable' if p is None else 'ok', p_value=np.nan if p is None else p,
                 rhythm_status='unknown' if p is None else 'rhythmic' if p < resolved['rhythmic_alpha'] else 'not rhythmic')


def _filtered(hours, raw, filtering):
    try:
        return np.asarray(workbench.filter_rhythm_trace(hours, raw, filtering)['values'], float), ''
    except (ValueError, RuntimeError, workbench.cw.WorkbenchError) as error:
        return np.full(raw.shape, np.nan), str(error)


def _drift_evidence(evidence, population, resolved, filtering):
    """Fill in the slow-drift test, one call per measurement over all cells.

    The test averages frames into its own blocks and looks for single-frame
    spikes, so it reads single frames, not a frame mean. A ``trace_filter`` the
    caller asked for is applied first.
    """
    for metric, rows in evidence.groupby('metric', sort=False).groups.items():
        column = frame_column(metric, population)
        traces = {}
        for identity, cell in population.groupby('identity', sort=True):
            cell = cell.sort_values('frame_index', kind='stable')
            hours = cell.hours.to_numpy(float)
            raw = pd.to_numeric(cell[metric if filtering else column], errors='coerce').to_numpy(float)
            if filtering is not None:
                raw, _ = _filtered(hours, raw, filtering)
            usable = np.isfinite(hours) & np.isfinite(raw)
            if usable.sum() >= resolved['min_observations']:
                traces[int(identity)] = hours[usable], raw[usable]
        found = workbench.drift_tests(traces, resolved['params'])
        for index in rows:
            tested = found.get(int(evidence.at[index, 'identity']))
            if tested is None:
                continue
            evidence.at[index, 'significance_status'] = 'ok' if tested['p_value'] is not None else 'untestable'
            evidence.at[index, 'p_value'] = np.nan if tested['p_value'] is None else tested['p_value']
            evidence.at[index, 'significance_run_record_json'] = tested['workbench_run_record_json']
            if tested.get('reason') and not evidence.at[index, 'reason']:
                evidence.at[index, 'reason'] = tested['reason']
    return evidence


def _adjust_evidence(evidence, resolved, fft_component_test):
    """Correct over the original full cell family, including parallel batches."""
    if not fft_component_test:
        for metric, indices in evidence.groupby('metric', sort=False).groups.items():
            evidence.loc[indices, 'q_value'] = workbench.adjust_pvalues(evidence.loc[indices, 'p_value'].to_numpy(float), resolved['multiple_testing'])
        tested = evidence.significance_status.eq('ok') & np.isfinite(evidence.q_value)
        evidence.loc[tested, 'rhythm_status'] = np.where(evidence.loc[tested, 'q_value'] < resolved['rhythmic_alpha'], 'rhythmic', 'not rhythmic')
    return evidence

def strongest_display_component(result):
    """Largest-amplitude returned component in the declared band; no refitting."""
    try:
        components = json.loads(result.get('estimate_components_json') or '[]')
        params = json.loads(result.get('applied_settings_json') or '{}')
        low, high = params.get('period_search_hours', [2., 48.])
        eligible = [c for c in components if low <= float(c['period_hours']) <= high
                    and np.isfinite(float(c.get('amplitude', np.nan)))
                    and ('rae' not in c or (c['rae'] is not None and np.isfinite(float(c['rae'])) and float(c['rae']) < 1))]
        return max(eligible, key=lambda c: abs(float(c['amplitude']))) if eligible else None
    except (TypeError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _fft_nlls_display_fit(segment: pd.DataFrame, result: pd.Series) -> np.ndarray:
    """Put only the strongest native component on its parent trace's scale."""
    empty = np.full(len(segment), np.nan)
    if result.get('trace_view') != 'detrended':
        return empty
    try:
        estimate = {'method': 'fft_nlls', 'diagnostics': json.loads(result.get('estimate_diagnostics_json') or '{}'), 'components': json.loads(result.get('estimate_components_json') or '[]')}
    except (TypeError, ValueError, json.JSONDecodeError):
        return empty
    component = strongest_display_component(result)
    if component is None:
        return empty
    # Evaluate the returned component in its native clock and amplitude units.
    index = estimate['components'].index(component)
    if component.get('native_parameters'):
        native = np.asarray(workbench.fft_component_values(segment.hours.to_numpy(float), estimate)[index], float)
    else:
        # Older saved models contain the returned amplitude/period/phase only.
        origin = estimate['diagnostics'].get('phase_zero_timestamp')
        if not origin:
            return empty
        zero = (pd.Timestamp(origin) - pd.Timestamp('2000-01-01')).total_seconds() / 3600
        native = float(component['amplitude']) * np.cos(
            2 * np.pi * (segment.hours.to_numpy(float) - zero - float(component['phase_hours'])) / float(component['period_hours']))
    processed = segment.processed_value.to_numpy(float)
    displayed = segment.value.to_numpy(float)
    usable = np.isfinite(processed) & np.isfinite(displayed)
    if usable.sum() < 2 or np.ptp(processed[usable]) <= 0:
        return empty
    native += np.mean(processed[usable] - native[usable])
    design = np.column_stack([processed[usable], np.ones(usable.sum())])
    slope, intercept = np.linalg.lstsq(design, displayed[usable], rcond=None)[0]
    reproduced = slope * processed[usable] + intercept
    if not np.allclose(reproduced, displayed[usable], rtol=1e-8, atol=1e-10):
        return empty
    time = segment.hours.to_numpy(float)
    native[(time < np.nanmin(time[usable])) | (time > np.nanmax(time[usable]))] = np.nan
    native[~usable] = np.nan
    return slope * native + intercept


def add_period_display(points: pd.DataFrame, evidence: pd.DataFrame) -> pd.DataFrame:
    """Style the display from saved period evidence without changing the test."""
    styled = points.copy()
    styled['descriptive_fit'] = np.nan
    styled['fit_kind'] = 'none'
    styled['period_test_significant'] = False
    for (identity, metric), indices in styled.groupby(['identity', 'metric'], sort=False).groups.items():
        matched = evidence.loc[evidence.identity.eq(identity) & evidence.metric.eq(metric)]
        if len(matched) != 1:
            continue
        result = matched.iloc[0]
        period = pd.to_numeric(result.get('period_hours'), errors='coerce')
        p_value = pd.to_numeric(result.get('p_value'), errors='coerce')
        alpha = pd.to_numeric(result.get('alpha'), errors='coerce')
        styled.loc[indices, 'period_test_significant'] = bool(result.get('rhythm_status') == 'rhythmic' and result.get('significance_status') == 'ok' and np.isfinite(p_value) and np.isfinite(alpha) and (p_value < alpha))
        if not np.isfinite(period) or period <= 0:
            continue
        segment = styled.loc[indices]
        if result.get('estimation_method') == 'fft_nlls':
            fitted = _fft_nlls_display_fit(segment, result)
            styled.loc[indices, 'descriptive_fit'] = fitted
            if np.isfinite(fitted).any():
                styled.loc[indices, 'fit_kind'] = 'strongest native FFT-NLLS component'
        else:
            styled.loc[indices, 'descriptive_fit'] = workbench.descriptive_cosinor_fitted_values(segment.hours.to_numpy(float), segment.value.to_numpy(float), float(period))
            styled.loc[indices, 'fit_kind'] = 'descriptive single cosinor'
    return styled

def _describe_stretch(settings, tests, stretch, metrics, period_testing):
    """Say on the figure that each cell shows a chosen stretch, and what that does to its test."""
    length = f"{stretch['hours'] / 24:g} days" if stretch['hours'] % 24 == 0 else f"{stretch['hours']:g} h"
    allowed = ('The p-value allows for that choice: the same search was repeated on noise.'
               if stretch['test'] != 'none' else
               'The test does not allow for that choice, so it calls more cells rhythmic than a test of whole recordings.')
    settings.update(best_stretch=stretch, title=f"{settings['title']} | most rhythmic {length} of each cell",
        claim=f"Each cell shows only its most rhythmic {length}, chosen for the best {stretch['period_min_hours']:g}-"
              f"{stretch['period_max_hours']:g} h cosine fit. {allowed} Peak times cannot be compared between cells. {settings['claim']}",
        time_label=f"Hours into each cell's most rhythmic {length}")
    if len(metrics) == 1:
        settings['identity_annotations'] = {
            row.identity: ((f'{row.period_hours:.1f} h, ' if period_testing and pd.notna(row.period_hours) else '')
                           + f'from {row.stretch_start_hours:g} h' if pd.notna(row.stretch_start_hours) else '')
            for row in tests.itertuples()}


def sampling_words(sampling):
    """How the readings were taken, for a title: "2 h averages" or "one reading every 2 h"."""
    every = f"{sampling['every_hours']:g} h"
    if sampling['method'] == 'nearest':
        return f'one reading every {every}'
    window = sampling['window_minutes']
    return f'{every} averages' if window in (None, 60 * sampling['every_hours']) else f'{window / 60:g} h averages every {every}'


def _describe_sampling(settings, sampling, frame, light, filtering, preprocessing):
    """Say on the figure that each point is a chosen reading, not a frame."""
    words = sampling_words(sampling)
    averaged = sampling['method'] == 'average' and filtering is None and preprocessing is None
    title, claim = settings['title'], settings['claim']
    if averaged and light is not None:
        title = title.replace(' → mean3', '')
        claim = claim.replace('a centered three-frame mean of ', '')
    if averaged:
        settings['labels'] = [describe(frame_column(name, frame)).label for name in settings['metrics']]
    renamed = title.replace('Native-frame cell traces', f'Cell traces, {words}')
    settings.update(timepoints=sampling, title=renamed if renamed != title else f'{title} | {words}',
                    claim=f'Each trace is {words}, taken before detrending. {claim}')


def prepare(source, options, *, progress=None, workers=1):
    frame = source.table('cell_frame.csv')
    metrics = list(options.get('metrics'))
    if not metrics or len(metrics) != len(set(metrics)) or any((m not in frame for m in metrics)):
        raise ValueError('metrics must be distinct, nonempty columns of cell_frame.csv')
    if any((not pd.api.types.is_numeric_dtype(frame[m]) for m in metrics)):
        raise ValueError('metrics must be numeric columns')
    requested = options.get('cells')
    identities = selected_cells(frame, requested)
    if len(identities) != len(set(identities)) or not identities:
        raise ValueError('cells must name distinct measured cell numbers')
    if not identities:
        raise ValueError('cell_frame.csv contains no cells')
    clock = recording_clock(frame)
    population = frame
    roi = roi_settings(options.get('cell_roi'))
    share = None
    if roi is not None:
        identities, share = cells_in_roi(frame, identities, roi)
    frame = pd.concat([native_cell(frame, identity, clock).assign(identity=identity) for identity in identities], ignore_index=True)
    rows, columns = grid_shape(len(identities), options.get('grid_rows'), options.get('grid_columns'))
    fft_component_test = options.get('fft_component_test')
    if fft_component_test is None:
        fft_component_test = False
    if not isinstance(fft_component_test, bool):
        raise ValueError('fft_component_test must be true or false')
    if fft_component_test and options.get('significance_method') is not None:
        raise ValueError('Set fft_component_test=false to select a periodogram significance method')
    resolved = workbench.resolve_analysis_options({**RHYTHM_DEFAULTS, **source.module_params('rhythms')}, options.get)
    if fft_component_test:
        resolved['significance_method'] = 'fft_component'
        resolved['params'] = {**resolved['params'], 'primary_rhythm_test': 'fft_component', 'period_methods': ['fft_nlls']}
    view, normal = (options.get('trace_view'), options.get('trace_normalization'))
    config = options.get('trace_normalization_config')
    period_testing = options.get('period_testing')
    if not isinstance(period_testing, bool):
        raise ValueError('period_testing must be true or false')
    hour_ticks = parse_hours_per_tick(options.get('hour_ticks'))
    stretch = workbench.stretch_settings(options.get('best_stretch'))
    sampling = workbench.sampling_settings(options.get('timepoints'))
    points, tests = trace_data(
        frame, metrics, identities, resolved, view, normal, config,
        period_testing=period_testing, fft_component_test=fft_component_test,
        recording=getattr(source, 'stem', None),
        component_surrogates=options.get('component_surrogates') or 199,
        component_block_hours=options.get('component_block_hours') or 4.0,
        component_seed=options.get('component_seed') or 20260923,
        filtering=options.get('trace_filter'),
        preprocessing=recipe(options.get('preprocessing')),
        progress=progress,
        workers=workers,
        population=population, stretch=stretch, sampling=sampling,
    )
    if share is not None:
        tests['roi_share'] = tests.identity.map(share)
    reference_style = period_testing and len(metrics) == 1 and (resolved['multiple_testing'] == 'none')
    presentation = options.get('grid_presentation') or {}
    if reference_style or (period_testing and ('fit' in presentation.get('trace_layers', []) or presentation.get('show_fit') is True)):
        points = add_period_display(points, tests)
    finite = frame.hours.to_numpy(float) if stretch is None else np.array([0., stretch['hours']])
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise ValueError('cell_frame.csv has no finite recording time')
    from pymicroglia.visualisation.time_guides import time_guides
    time_guides([finite.min(), finite.max()], options.get('time_guides_hours'), options.get('time_guides_offset_hours', 0.0))
    native_fit = resolved['method'] == 'fft_nlls'
    fit_label = 'Strongest native FFT-NLLS component' if native_fit and view == 'detrended' else '' if native_fit else 'Descriptive cosinor fit'
    fit_claim = 'Dotted curves show only the strongest eligible native FFT-NLLS component, on the parent trace scale.' if native_fit and view == 'detrended' else 'No model curve is substituted because the exact FFT-NLLS model is on the detrended scale.' if native_fit else 'Dotted fits describe the displayed trace at each tested period.'
    light = next((one.label for one in LIGHT_MEASURES.values() if metrics == [one.mean3]), None)
    total_default = fft_component_test and light is not None
    detrend_name = str(resolved['detrend']).replace('_', ' ')
    title = (f'Native-frame cell traces | {light.lower()} → mean3 → {detrend_name} → FFT-NLLS component test'
             if total_default else
             f'Native-frame cell traces | {detrend_name} | FFT-NLLS component test'
             if fft_component_test else
             f"Native-frame cell traces | {'Slow-drift' if resolved['significance_method'] == workbench.DRIFT_TEST else str(resolved['significance_method']).replace('_', ' ').title()} period test: uncorrected p"
             if resolved['multiple_testing'] == 'none' else 'All measured cell traces')
    claim = (f'Each cell retains its original observed clock; a centered three-frame mean of {light.lower()} is fitted by FFT-NLLS after {detrend_name} detrending. Red means an uncorrected conditional component test p < 0.05. Dotted curves show only the strongest eligible native FFT-NLLS component on its parent trace scale.'
             if total_default else
             f'Each selected measurement is fitted by FFT-NLLS after {detrend_name} detrending. Red means an uncorrected conditional component test p < 0.05. Dotted curves show only the strongest eligible native FFT-NLLS component on its parent trace scale.'
             if fft_component_test else
             f'Each cell is measured at its original time points; display traces are normalized independently, and measured values before display scaling are period-tested with uncorrected p-values. {fit_claim}'
             if resolved['multiple_testing'] == 'none' and period_testing else
             'Every selected cell retains its original clock; each displayed measurement is normalized independently.')
    settings = {'identities': identities, 'rows': rows, 'columns': columns, 'metrics': metrics, 'labels': [describe(name).label for name in metrics], 'unit': 'Self-normalized' if normal != 'none' else 'Original units', 'xlim': [float(finite.min()), float(finite.max())], 'title': title, 'trace_view': view, 'trace_normalization': normal, 'trace_normalization_config': config, 'period_testing': period_testing, 'hour_ticks': hour_ticks, 'time_guides_hours': options.get('time_guides_hours'), 'time_guides_offset_hours': options.get('time_guides_offset_hours', 0.0), 'period_display_style': reference_style, 'multiple_testing': resolved['multiple_testing'], 'rhythmic_alpha': resolved['rhythmic_alpha'], 'fit_method': resolved['method'], 'fit_label': fit_label, 'significance_method': resolved['significance_method'], 'detrend': resolved['detrend'], 'fft_component_test': fft_component_test, 'component_surrogates': options.get('component_surrogates'), 'component_block_hours': options.get('component_block_hours'), 'component_seed': options.get('component_seed'), 'workbench_version': workbench.WORKBENCH_VERSION, 'claim': claim, 'output_name': 'all-cell-trace-grid'}
    if stretch is not None:
        _describe_stretch(settings, tests, stretch, metrics, period_testing)
    if sampling is not None:
        _describe_sampling(settings, sampling, frame, light, options.get('trace_filter'), options.get('preprocessing'))
    if roi is not None:
        settings.update(cell_roi=roi, title=f"{settings['title']} | cells {roi_words(roi)}",
                        claim=f"Only cells {roi_words(roi)} are drawn. {settings['claim']}")
    annotations = tests.copy() if settings['period_display_style'] else tests
    if settings['period_display_style'] and resolved['multiple_testing'] == 'none':
        annotations['q_value'] = np.nan
    settings['preprocessing'] = recipe(options.get('preprocessing'))
    auxiliary = {'statistics.csv': tests, 'settings.csv': pd.DataFrame([{'settings_json':json.dumps(settings)}]),
                 'input_traces.csv': points[['identity', 'metric', 'frame_index', 'hours', 'raw_value', 'filtered_value', 'processed_value']].copy()}
    if fft_component_test:
        component_rows = []
        for result in tests.itertuples():
            for component in json.loads(result.component_results_json):
                component_rows.append({'identity': result.identity, 'metric': result.metric,
                                       'recording': getattr(source, 'stem', None), **component})
        auxiliary['components.csv'] = pd.DataFrame(component_rows)
    return PreparedViews({'traces': {'table': points, 'settings': settings, 'annotations': annotations}},
        auxiliary=auxiliary,
        wording={'title':settings['title'], 'claim':settings['claim']}), tests
