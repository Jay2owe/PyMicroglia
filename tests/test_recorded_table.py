"""The plotted table a figure carries is described without ReproFig reading all of it."""
import numpy as np
import pytest
from reprofig import table_from_data

from pymicroglia.visualisation.bundle import recorded_table, table_bytes

TABLES = {
    "numbers and gaps": {"hours": np.arange(5.0), "cell": [1, 2], "note": ["a", "b,c", 'say "x"', "two\nlines", ""]},
    "one empty cell": {"only": [""]},
    "no rows": {"a": [], "b": []},
    "no columns": {},
    "awkward names": {"a,b": [1], 'c"d': [2], "e\nf": [3]},
    "carriage return": {"a": ["x\r\ny", "z"]},
    "mark at the start": {"\ufeffa": [1.0]},
    "accents": {"période": ["é", "µ"]},
}


@pytest.mark.parametrize("name", TABLES)
def test_same_record_as_reprofig_makes(name):
    table = TABLES[name]
    text, about = table_bytes(table), {"name": "plotted_data", "purpose": "plot_and_statistics"}
    rows = max(map(len, table.values()), default=0)
    assert recorded_table(text, rows, **about) == table_from_data(text, **about)
