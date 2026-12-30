"""The run id changes when data move or are measured again; seeded results must not."""
import json
import numpy as np
import pandas as pd
import pytest
from pymicroglia.pipelines._contracts import content_id
from pymicroglia.pipelines.audit.benchmarks import generate_development
from pymicroglia.pipelines.behaviour import samples as behaviour_samples
from pymicroglia.pipelines.behaviour.inputs import learning_membership
from pymicroglia.pipelines.coordination import samples as coordination_samples
from pymicroglia.states import behaviour_support
from pymicroglia.pipelines.intervention.controls import compare_units
from tests import (test_audit_options, test_behaviour_inputs, test_behaviour_samples, test_coordination_samples,
                   test_intervention_controls, test_intervention_patterns)

RUNS = ['run-in-folder-' + name for name in 'abcd']


def under(monkeypatch, module, run):
    """Resolve the module's fixture as if its measurement run had this id."""
    original = getattr(module.resolve_request, 'original', module.resolve_request)

    def resolve(*args, **kwargs):
        return original(*args, **{**kwargs, 'source_run': run})
    resolve.original = original
    monkeypatch.setattr(module, 'resolve_request', resolve)


def same(results):
    assert len({json.dumps(value, sort_keys=True, default=str) for value in results}) == 1


def test_paired_response_association(tmp_path, monkeypatch):
    results = []
    for run in RUNS:
        under(monkeypatch, test_intervention_patterns, run)
        _, tables, _, resolved = test_intervention_patterns.fixture(tmp_path / run)
        data = test_intervention_patterns.calculate(resolved, tables)
        native = {row['association_id']: row['native_result'] for row in data['native_details'].to_dict('records')}
        results.append(sorted([row['reference'], row['target'], row['p_value'], native[row['association_id']].get('null_distribution')]
                              for row in data['associations'].to_dict('records')
                              if native[row['association_id']]['status'] == 'tested'))
    assert results[0] and 1 <= len(results[0][0][3]) < 40320  # drawn at random, not every ordering
    same(results)


def test_independent_control_comparison(tmp_path, monkeypatch):
    results = []
    for run in RUNS:
        under(monkeypatch, test_intervention_controls, run)
        (tmp_path / run).mkdir()
        _, tables, _, resolved = test_intervention_controls.fixture(tmp_path / run, count=8)
        data, settings = test_intervention_controls.data_for(resolved, tables)
        rows, _, _, details = compare_units(data, resolved, settings)
        native = details[0]['native_result']
        assert not native['exact']
        results.append([rows[0]['p_value'], np.asarray(native['null_distribution']).tolist()])
    same(results)


def test_behaviour_sample_comparison():
    tables = []
    for condition, labels in [('control', [0, 0, 0, 1]), ('treated', [0, 1, 1, 1])]:
        for index in range(6):
            movie = condition + str(index)
            tables.append(test_behaviour_samples.times(labels, [0., .5, 1., 1.5], movie, movie, condition))
    population = behaviour_samples.aggregate(test_behaviour_samples.concatenate(*tables), 'mean')['unit_metrics']
    results = []
    for run in RUNS:
        moved = population.assign(unit_id=[content_id([run, name]) for name in population['sample']]).sort_values('unit_id')
        names = dict(zip(moved.unit_id, moved['sample']))
        _, _, details, _ = behaviour_samples.compare_samples(moved, {**test_behaviour_samples.OPTIONS, 'metrics': ['occupancy_observed']})
        results.append([[names[unit] for unit in row[side]] for row in details for side in ('reference_unit_ids', 'target_unit_ids')])
    assert results[0][0] == ['control' + str(index) for index in range(6)]
    same(results)


def test_coordination_sample_comparison(tmp_path):
    resolved, _ = test_coordination_samples.fixture(tmp_path)
    settings = coordination_samples.policy(resolved.request)
    definitions = pd.DataFrame([{'question_id': 'q', 'question': 'same-time', 'value_kind': 'association', 'is_hypothesis': True}])
    results = []
    for run in RUNS:
        units = pd.DataFrame([{'question_id': 'q', 'unit_id': content_id([run, condition, index]), 'sample': f'{condition}-{index}',
            'sample_confirmed': True, 'condition': condition, 'value': index + 3. * (condition == 'treated'), 'formal_eligible': True,
            'status': 'available', 'reason': '', 'inference_exclusions': []} for condition in ('control', 'treated') for index in range(4)]).sort_values('unit_id')
        names = dict(zip(units.unit_id, units['sample']))
        _, _, details = coordination_samples.comparisons(units, definitions, settings, resolved.request.inference)
        results.append([[names[unit] for unit in details[0][side]] for side in ('reference_unit_ids', 'target_unit_ids')])
    assert results[0][0] == ['control-' + str(index) for index in range(4)]
    same(results)


@pytest.mark.parametrize('balance', ['sample_cell', 'cell'])
def test_learning_frames(tmp_path, monkeypatch, balance):
    results = []
    for run in RUNS:
        under(monkeypatch, test_behaviour_inputs, run)
        resolved, _, _, _, data = test_behaviour_inputs.execute(tmp_path / run)
        members = learning_membership(data['observations'], {**resolved.request.learning, 'balance': balance})
        chosen = members[['observation_id']].merge(data['observations'], on='observation_id', how='left')
        results.append(chosen[['movie', 'identity', 'frame_index']].to_numpy().tolist())
    assert len(results[0]) > 10
    same(results)


def test_held_out_representative_frames():
    settings = behaviour_support.policy({'method': 'heldout_multimodality'})
    results = []
    for run in RUNS:
        frame = pd.DataFrame([{'role': role, 'group': group, 'group_id': content_id([run, group]), 'source_run': run, 'movie': group,
            'identity': identity, 'observation_id': content_id([run, group, identity, index]), 'frame_index': index, 'within_range': True,
            'time_status': 'recorded', 'feature_fraction': 1.}
            for role, group in [('development', 'a'), ('development', 'b'), ('confirmation', 'c'), ('confirmation', 'd')]
            for identity in (7, 8, 9) for index in range(30)])
        chosen = behaviour_support.representatives(frame, settings)[['observation_id']].merge(frame, on='observation_id', how='left')
        results.append(chosen[['role', 'movie', 'identity', 'frame_index']].to_numpy().tolist())
    same(results)


def test_audit_profiles_and_made_up_traces(monkeypatch):
    hours = np.arange(96.)
    table = pd.DataFrame([{'stem': movie, 'identity': identity, 'frame_index': int(hour), 'hours': hour, 'signal': hour * identity}
                          for movie in 'ab' for identity in range(1, 7) for hour in hours])
    population = {'mode': 'representative', 'per_stratum': 2, 'seed': 6, 'duration_edges_hours': [48], 'missing_edges': [.5]}
    results = []
    for run in RUNS:
        under(monkeypatch, test_audit_options, run)
        request = test_audit_options.resolved({'cell_frame': table}, population=population, biological_samples={'a': 'one', 'b': 'two'})
        made = generate_development(request)
        assert all(row['key']['cell']['source_run'] == run for row in request.population_inventory)
        results.append([[(row['metadata']['cell']['movie'], row['metadata']['cell']['identity']) for row in request.profiles],
                        made.traces['values'].tolist()])
    assert len(results[0][0]) == 4
    same(results)
