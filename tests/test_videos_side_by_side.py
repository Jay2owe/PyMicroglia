"""Videos made together are the videos made one after another."""
import contextvars
import threading

import pytest

from pymicroglia.pipelines import _page_workers
from pymicroglia.video import _together as videos


@pytest.fixture
def room(monkeypatch):
    monkeypatch.setattr(_page_workers, "worker_count", lambda: 8)
    monkeypatch.setattr(_page_workers, "_free_memory", lambda: 8000)


def test_results_keep_their_order_and_the_callers_settings(room):
    setting = contextvars.ContextVar("setting", default="unset")
    setting.set("chosen")
    together = threading.Barrier(3, timeout=30)   # passes only if all three run at once

    def make(name):
        together.wait()
        return name, setting.get()
    assert videos.side_by_side(make, "abc", bytes_each=1000) == [(name, "chosen") for name in "abc"]


def test_the_first_failed_video_stops_the_action(room):
    def make(name):
        if name != "a":
            raise ValueError(name)
        return name
    with pytest.raises(ValueError, match="b"):
        videos.side_by_side(make, "abc", bytes_each=1000)


@pytest.mark.parametrize("helpers, free, expected", [
    (8, 8000, 4), (8, 4000, 2), (8, 100, 1), (3, 8000, 3), (1, 8000, 1), (8, None, 4)])
def test_how_many_are_made_at_once(monkeypatch, helpers, free, expected):
    monkeypatch.setattr(_page_workers, "worker_count", lambda: helpers)
    monkeypatch.setattr(_page_workers, "_free_memory", lambda: free)
    assert videos.at_once(4, 1000) == expected


def test_one_at_a_time_uses_the_calling_thread(monkeypatch):
    monkeypatch.setattr(videos, "at_once", lambda *a: 1)
    here = threading.get_ident()
    assert videos.side_by_side(lambda _: threading.get_ident(), "ab", bytes_each=1) == [here, here]


def test_numbers_are_mixed_by_the_callers_rules(room):
    import numpy as np

    def kind(_):
        return type(np.float32(3) * 0.1)
    assert videos.side_by_side(kind, "ab", bytes_each=1) == [kind(None)] * 2
