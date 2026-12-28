"""A recording in which no two names share a track keeps its final corrections."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymicroglia.tracking.completed_feedback import LINEAGE_EVIDENCE, empty_lineage_evidence, methods

ENGINE = Path(__file__).parents[1] / 'src/pymicroglia/tracking/data/completed_feedback_engine'


def _recording():
    """One tracked cell beside a small piece the stage would join, given evidence for the pair."""
    labels = np.zeros((3, 30, 30), np.uint16)
    labels[:, 5:15, 5:15] = 10
    labels[:, 10:12, 15:17] = 20
    points = pd.DataFrame(dict(frame=range(3), state='observed', strong=True, x=9, y=9, radius_px=5))
    return labels, points


def test_no_pairs_changes_nothing_and_does_not_stop():
    labels, points = _recording()
    with methods(ENGINE) as sequence:
        fragment = sequence.fragment
        tables = dict(lineage_union_audit=fragment.table_boundary(pd.DataFrame()),
                      lineage_union_applications=pd.DataFrame())
        with pytest.raises(ValueError, match='lacks independent-track evidence'):
            fragment.fragments(labels, points, tables)
        with empty_lineage_evidence(fragment.local_fragment_reunion):
            result, found, changed = fragment.fragments(labels, points, tables)
    np.testing.assert_array_equal(result, labels)
    assert not changed.any()
    audit = found['fragment_reunion_audit']
    assert audit.preliminary.any() and not audit.applied.any()


def test_rows_without_a_heading_still_stop():
    labels, points = _recording()
    with methods(ENGINE) as sequence:
        reunion = sequence.fragment.local_fragment_reunion
        original = reunion.correct
        partial = pd.DataFrame([dict.fromkeys(LINEAGE_EVIDENCE[:-1], 1)])
        with empty_lineage_evidence(reunion), pytest.raises(ValueError, match='lacks independent-track evidence'):
            reunion.correct(labels, points, partial)
        assert reunion.correct is original


def test_evidence_for_the_pair_still_joins_it():
    labels, points = _recording()
    evidence = pd.DataFrame([dict(zip(LINEAGE_EVIDENCE, (10, 20, 4, 1.0, 1.0, 0.2)))])
    with methods(ENGINE) as sequence:
        reunion = sequence.fragment.local_fragment_reunion
        plain, _, _ = reunion.correct(labels, points, evidence)
        with empty_lineage_evidence(reunion):
            wrapped, _, _ = reunion.correct(labels, points, evidence)
    np.testing.assert_array_equal(wrapped, plain)
    assert (wrapped == 20).sum() == 0
