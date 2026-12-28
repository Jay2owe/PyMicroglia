"""A recording in which no object ever carries two motion tracks still parses."""
import importlib.util
import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymicroglia.tracking.completed_evidence import _track_ids_as_text

ENGINE = Path(__file__).parents[1] / 'src/pymicroglia/tracking/data/motion_engine/code'


def _parser(monkeypatch):
    monkeypatch.syspath_prepend(str(ENGINE))
    spec = importlib.util.spec_from_file_location('engine_persistence_under_test', ENGINE / 'persistence.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._parse_green_tracks


def _saved(ids):
    table = pd.DataFrame(dict(t=range(len(ids)), local_id=1, green_track_ids=ids))
    return pd.read_csv(io.StringIO(table.to_csv(index=False)))


def test_single_track_ids_survive_the_saved_table(monkeypatch):
    parse = _parser(monkeypatch)
    table = _saved(['7', '', '12'])
    with pytest.raises(ValueError, match='7.0'):
        parse(table.green_track_ids[0])
    assert [parse(v) for v in _track_ids_as_text(table).green_track_ids] == [{7}, set(), {12}]


def test_tables_that_already_parse_are_untouched(monkeypatch):
    parse = _parser(monkeypatch)
    for ids, expected in ((['7;9', '', '3'], [{7, 9}, set(), {3}]), (['7', '3'], [{7}, {3}]), (['', ''], [set(), set()])):
        assert [parse(v) for v in _track_ids_as_text(_saved(ids)).green_track_ids] == expected
    table = _saved(['7;9', ''])
    assert _track_ids_as_text(table) is table
    assert _track_ids_as_text(pd.DataFrame(dict(t=np.arange(2)))).columns.tolist() == ['t']
