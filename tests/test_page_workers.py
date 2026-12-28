"""Pipeline pages drawn by helper processes are filed as if drawn one after another."""
from concurrent.futures import Future

import pytest

from pymicroglia.pipelines import _page_workers as workers, _saved_figures
from pymicroglia.visualisation import _ledger


class Later:
    """A pool whose pages finish only when asked, in any order."""

    def __init__(self, answers):
        self.answers, self.futures = list(answers), []

    def submit(self, blob):
        future, answer = Future(), self.answers[len(self.futures)]
        self.futures.append(future)
        future.set_exception(answer) if isinstance(answer, Exception) else future.set_result(answer)
        return future


@pytest.fixture
def filed(monkeypatch):
    seen = []
    monkeypatch.setattr(_ledger, "release", lambda rows: seen.append(("filed", rows)))
    monkeypatch.setattr(_saved_figures, "save_page", lambda *a, **k: seen.append(("drawn here", a, k)))
    return seen


def test_rows_are_filed_in_page_order(monkeypatch, filed):
    monkeypatch.setattr(workers, "_active", Later([(True, ["one"]), (True, ["two"]), (True, ["three"])]))
    with workers.Pages() as pages:
        for name in "abc":
            pages.save(name)
        assert filed == []
    assert filed == [("filed", ["one"]), ("filed", ["two"]), ("filed", ["three"])]


def test_a_lost_helper_or_unsendable_page_is_drawn_by_the_caller(monkeypatch, filed):
    monkeypatch.setattr(workers, "_active", Later([workers.Lost("gone"), (True, ["two"])]))
    unsendable = lambda: None  # noqa: E731
    with workers.Pages() as pages:
        pages.save("a", overwrite=False)
        pages.save(unsendable)
        pages.save("b")
    assert filed == [("drawn here", ("a",), {"overwrite": True}), ("drawn here", (unsendable,), {}), ("filed", ["two"])]


def test_a_page_that_fails_stops_the_run(monkeypatch, filed):
    monkeypatch.setattr(workers, "_active", Later([(True, ["one"]), (False, ValueError("bad page")), (True, ["three"])]))
    with pytest.raises(ValueError, match="bad page"):
        with workers.Pages() as pages:
            for name in "abc":
                pages.save(name)
    assert filed == [("filed", ["one"])]


def test_number_of_helpers(monkeypatch):
    monkeypatch.delenv(workers.VARIABLE, raising=False)
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 32)
    monkeypatch.setattr(workers, "_free_memory", lambda: 64 * 1024 ** 3)
    assert workers.worker_count() == workers.MOST
    monkeypatch.setattr(workers, "_free_memory", lambda: 4 * 1024 ** 3)
    assert workers.worker_count() == 3
    monkeypatch.setattr(workers, "_free_memory", lambda: 1024 ** 3)
    assert workers.worker_count() == 1
    monkeypatch.setattr(workers, "_free_memory", lambda: None)
    assert workers.worker_count() == workers.MOST
    monkeypatch.setattr(workers.os, "cpu_count", lambda: 1)
    assert workers.worker_count() == 1
    monkeypatch.setenv(workers.VARIABLE, "3")
    assert workers.worker_count() == 3
    for wrong in ("0", "-1", "many"):
        monkeypatch.setenv(workers.VARIABLE, wrong)
        with pytest.raises(ValueError, match=workers.VARIABLE):
            workers.worker_count()


def test_one_helper_means_none(monkeypatch):
    monkeypatch.setenv(workers.VARIABLE, "1")
    with workers.helpers():
        assert workers._active is None


def test_real_helpers_answer_and_stop(monkeypatch):
    monkeypatch.setenv(workers.VARIABLE, "2")
    with workers.helpers():
        pool = workers._active
        with workers.helpers():
            assert workers._active is pool
        with pytest.raises(AttributeError):
            with workers.Pages() as pages:
                pages.save("not a page", "folder", "name", sources=[], settings={}, claim="")
        for process in pool.processes:
            process.kill()
            process.wait()
        with pytest.raises(workers.Lost):
            pool.submit(b"anything").result()
    assert workers._active is None
    assert all(process.poll() is not None for process in pool.processes)
