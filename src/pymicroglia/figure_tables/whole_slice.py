"""One trace for the whole slice: its cells' light added together, two ways."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .. import workbench
from ..measure.modules.rhythms import DEFAULTS
from ..measure.signal import LIGHT_MEASURES, frame_column
from ..visualisation.labels import describe
from .all_cell_traces import sampling_words
from .cell_grid_inputs import identities as selected_cells, recording_clock
from .cell_roi import cells_in_roi, roi_settings, roi_words
from .prepared import PreparedViews


def added_traces(light, hours, *, params, sampling=None, min_tracked_hours=72., min_readings=12,
                 scaling='zscore', scaling_config=None):
    """Add one recording's cells together, after scaling each and as measured.

    ``light`` is a table of cells by frame on the clock ``hours``. ``scaled``
    removes each cell's own baseline, scales it, then adds the cells tracked for
    long enough. ``total`` adds every cell's light, then removes one baseline.
    Neither is divided by the number of cells, and a cell adds nothing while it
    is not tracked. Returns the two traces, each cell's part, and why cells were
    left out of ``scaled``.
    """
    hours = np.asarray(hours, float)
    step = float(np.median(np.diff(hours)))
    if sampling is not None:
        params = workbench.sampled_params(params, hours, sampling)

    def read(values):
        if sampling is None:
            return hours, np.asarray(values, float)
        found = workbench.sample_trace(hours, values, sampling)
        return found['hours'], found['values']

    parts, cells = [], []
    for identity, row in light.iterrows():
        values = row.to_numpy(float)
        clock, readings = read(values)
        tracked, count = float(np.isfinite(values).sum() * step), int(np.isfinite(readings).sum())
        reason = (f'tracked for {tracked:g} h, under {min_tracked_hours:g} h' if tracked < min_tracked_hours else
                  f'{count} readings, under {min_readings}' if count < min_readings else '')
        if not reason:
            level = workbench.remove_baseline(clock, readings, params)
            seen, scaled = np.isfinite(level), np.full(len(clock), np.nan)
            # Removing the baseline of a constant trace leaves rounding noise, so test the readings too.
            if min(np.ptp(level[seen]), np.ptp(readings[seen])) <= 1e-9 * np.abs(readings[seen]).max():
                reason = 'light never changes'
            else:
                scaled[seen] = np.asarray(workbench.normalize_trace(
                    clock[seen], level[seen], scaling, detrended=True, **(scaling_config or {}))['values'], float)
                parts.append(pd.DataFrame({'identity': identity, 'hours': clock, 'reading': readings,
                                           'baseline_removed': level, 'scaled': scaled}))
        cells.append({'identity': identity, 'tracked_hours': tracked, 'readings': count,
                      'in_scaled': not reason, 'reason': reason})
    clock, total = read(workbench.add_traces(light.to_numpy(float))[0])
    present = np.isfinite(light.to_numpy(float)).sum(axis=0).astype(float)
    number = read(present)[1]
    traces = [pd.DataFrame({'hours': clock, 'light': total, 'value': workbench.remove_baseline(clock, total, params),
                            'cells': number, 'trace': 'total'})]
    if parts:
        value, count = workbench.add_traces([part.scaled for part in parts])
        traces.insert(0, pd.DataFrame({'hours': clock, 'light': np.nan, 'value': value, 'cells': count, 'trace': 'scaled'}))
    return (pd.concat(traces, ignore_index=True), pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(),
            pd.DataFrame(cells))


def prepare(source, options):
    frame = source.table('cell_frame')
    sampling = workbench.sampling_settings(options['timepoints'])
    metric = options['reporter_metric']
    if sampling is not None and sampling['method'] == 'average':
        metric = frame_column(metric, frame)  # averages of single frames, not of frame means
    if metric not in frame:
        raise ValueError(f'{metric} is not in cell_frame.csv')
    hours = recording_clock(frame)
    identities, share = selected_cells(frame, options['cells']), None
    roi = roi_settings(options['cell_roi'])
    if roi is not None:
        identities, share = cells_in_roi(frame, identities, roi)
    detrending = {name: value for name, value in options.items() if name.startswith('detrend') and value is not None}
    resolved = workbench.resolve_analysis_options({**DEFAULTS, **source.module_params('rhythms')}, {
        **workbench.CIRCADIAN_ANALYSIS_OPTION_DEFAULTS, **detrending}.get)
    chosen = frame[frame.identity.isin(identities)]
    if chosen.duplicated(['identity', 'frame_index']).any():
        raise ValueError('cell_frame.csv has two values for one cell in one frame')
    light = chosen.pivot(index='identity', columns='frame_index', values=metric).reindex(columns=hours.frame_index).astype(float)
    with workbench.analysis_session():
        traces, parts, cells = added_traces(
            light, hours.hours, params=resolved['params'], sampling=sampling,
            min_tracked_hours=float(options['min_tracked_hours']), min_readings=int(options['min_readings']),
            scaling=options['trace_normalization'], scaling_config=options['trace_normalization_config'])
    if share is not None:
        cells['roi_share'] = cells.identity.map(share)
    where = f' {roi_words(roi)}' if roi is not None else ''
    words = f'{sampling_words(sampling)}, whole recording' if sampling else 'every frame, whole recording'
    named = next((one.label for one in LIGHT_MEASURES.values() if metric in (one.column, one.mean3)), describe(metric).label)
    counted = int(cells.in_scaled.sum())
    scaled = traces[traces.trace.eq('scaled')]
    total = traces[traces.trace.eq('total')]
    baseline = {'asls': 'asymmetric least squares'}.get(resolved['detrend'], str(resolved['detrend']).replace('_', ' '))
    note = (f'Neither trace is divided by the number of cells, and a cell adds nothing while it is not tracked, so '
            f'losing or gaining cells also moves the total. Baseline removed: {baseline}.')
    return PreparedViews(
        {'scaled': dict(table=scaled, cells=counted, title=f'{counted} cells{where}, each scaled, then added together'),
         'total': dict(table=total, cells=len(cells), title=f'{len(cells)} cells{where}, light added together')},
        auxiliary={'whole_slice.csv': traces, 'cells.csv': cells, 'cell_parts.csv': parts,
                   'settings.csv': pd.DataFrame([{'settings_json': json.dumps(dict(
                       metric=metric, timepoints=sampling, cell_roi=roi, detrend=resolved['detrend']))}])},
        wording=dict(title=f"{f'Light added across cells{where}' if where else 'Whole-slice light'}: {words}", claim=f'{named} of the tracked cells{where}, added together.',
                     footnote=note)), None
