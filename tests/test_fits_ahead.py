"""Fits worked out in advance are the ones the loop would have made itself."""
import time

import numpy as np
import pandas as pd
import pytest

from pymicroglia import workbench
from pymicroglia._workbench import ahead as ahead_module
from pymicroglia._workbench.ahead import ahead
from pymicroglia.measure.modules.rhythms import DEFAULTS
from pymicroglia.pipelines import _page_workers

PARAMS = workbench.rhythm_params({**DEFAULTS, "frame_interval_minutes": 60.0})


def traces(count=6, length=72):
    generator = np.random.default_rng(4)
    hours = np.arange(length, dtype=float)
    return [(hours, 100 + index + 8 * np.sin(2 * np.pi * hours / (20 + index)) + generator.normal(size=length))
            for index in range(count)]


def same(left, right):
    assert left.keys() == right.keys()
    for name in left:
        if isinstance(left[name], dict):
            same(left[name], right[name])
        else:
            np.testing.assert_equal(left[name], right[name], err_msg=str(name))


@pytest.mark.parametrize("helpers", ["1", "3"])
def test_answers_are_the_ones_made_one_at_a_time(monkeypatch, helpers):
    requests = [("estimate_one", (hours, values, PARAMS, "lomb"), {"detrend": "none"}) for hours, values in traces()]
    plain = [workbench.estimate_one(*args, **kwargs) for _, args, kwargs in requests]
    sent = []
    monkeypatch.setenv(_page_workers.VARIABLE, helpers)
    for name in ("WORTH_STARTING", "WORTH_SHARING"):
        monkeypatch.setattr(ahead_module, name, 0.0)
    offer = _page_workers.offer
    monkeypatch.setattr(_page_workers, "offer", lambda *task: sent.append(offer(*task)) or sent[-1])
    with ahead(requests):
        assert len(ahead_module._finished) == len(requests)
        for (_, args, kwargs), expected in reversed(list(zip(requests, plain))):
            same(workbench.estimate_one(*args, **kwargs), expected)
        assert not ahead_module._finished
    assert any(future is not None for future in sent) == (helpers == "3")


def slowly(request):
    time.sleep(0.03)
    return True, request


def test_many_short_batches_start_the_helpers(monkeypatch):
    monkeypatch.setenv(_page_workers.VARIABLE, "2")
    monkeypatch.setattr(ahead_module, "WORTH_STARTING", 0.2)
    monkeypatch.setattr(ahead_module, "WORTH_SHARING", 0.0)
    monkeypatch.setattr(ahead_module, "_answer", slowly)
    with workbench.analysis_session():
        begun = []
        for _ in range(4):
            assert ahead_module.answers(["a", "b", "c"]) == [(True, "a"), (True, "b"), (True, "c")]
            begun.append(_page_workers.started())
    assert begun[0] is False and begun[-1] is True


def test_loading_libraries_does_not_start_the_helpers(monkeypatch):
    pauses = iter([0.4])

    def slow_at_first(request):
        time.sleep(next(pauses, 0.01))
        return True, request

    monkeypatch.setenv(_page_workers.VARIABLE, "2")
    monkeypatch.setattr(ahead_module, "WORTH_STARTING", 0.3)
    monkeypatch.setattr(ahead_module, "WORTH_SHARING", 0.0)
    monkeypatch.setattr(ahead_module, "_answer", slow_at_first)
    monkeypatch.setattr(ahead_module, "_finished_one", set())
    with workbench.analysis_session(), _page_workers.helpers(False):
        ahead_module.answers(["a", "b", "c", "d"])
        assert not _page_workers.started()
        assert _page_workers.spend(0) < 0.3


def test_a_failed_fit_raises_where_it_is_used():
    hours, values = traces(1)[0]
    bad = ("estimate_one", (hours, values, PARAMS, "lomb"), {"detrend": "no such baseline"})
    with pytest.raises(Exception) as plain:
        workbench.estimate_one(*bad[1], **bad[2])
    with ahead([bad, ("estimate_one", (hours, values, PARAMS, "lomb"), {})]):
        with pytest.raises(type(plain.value), match="no such baseline" if "no such baseline" in str(plain.value) else ""):
            workbench.estimate_one(*bad[1], **bad[2])


def test_replaced_functions_are_left_alone(monkeypatch):
    hours, values = traces(1)[0]
    monkeypatch.setattr(workbench, "estimate_one", lambda *a, **k: "replacement")
    requests = [("estimate_one", (hours, values + shift, PARAMS, "lomb"), {}) for shift in (0, 1)]
    with ahead(requests):
        assert not ahead_module._finished
        assert workbench.estimate_one(hours, values, PARAMS, "lomb") == "replacement"


def test_grouped_fits_lists_every_fit_the_table_needs(monkeypatch):
    from pymicroglia._workbench.estimates import grouped_fits
    frame = pd.concat([pd.DataFrame({"cell": index, "hours": hours, "value": values})
                       for index, (hours, values) in enumerate(traces(3))])
    frame.loc[frame.cell.eq(2), "value"] = 5.0
    settings = dict(group_columns=["cell"], value_column="value", params=PARAMS, method="fft_nlls",
                    significance_method="lomb")
    listed = grouped_fits(frame, **settings)
    assert len(listed) == 4
    plain = workbench.estimate_grouped_rhythms(frame, **settings)
    original = ahead_module._functions["estimate_one"]
    with ahead(listed):
        monkeypatch.setitem(ahead_module._functions, "estimate_one",
                            (lambda *a, **k: pytest.fail("fitted again"), original[1]))
        pd.testing.assert_frame_equal(workbench.estimate_grouped_rhythms(frame, **settings), plain)


def test_another_threads_helpers_are_not_used():
    import threading
    seen = []
    with _page_workers.helpers(pages=False):
        worker = threading.Thread(target=lambda: seen.append(_page_workers.offer("", len, ())))
        worker.start()
        worker.join()
    assert seen == [None]
