"""Work out a batch of independent Workbench calls before the loop that uses them.

    with ahead([("estimate_one", (hours, values, params, "lomb"), {"detrend": "none"}), ...]):
        ...  # the same calls, in any order, now return their finished answers

The loop is unchanged: a call that was listed returns its answer, or raises its
error; any other call runs normally. Short batches run in the calling process.
Long ones are shared with helper processes, which only changes the time taken.
"""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from functools import wraps
import hashlib
import inspect
import json
import multiprocessing
import time

import numpy as np

#: Seconds of fits, finished or still to do, that justify starting helpers, which takes about two.
WORTH_STARTING = 4.0
WORTH_SHARING = 0.3
_finished: dict = {}
_functions: dict = {}
_finished_one: set = set()


def _plain(value):
    """A hashable stand-in: equal for equal inputs, whatever object holds them."""
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, hashlib.sha1(np.ascontiguousarray(value).tobytes()).digest())
    if isinstance(value, dict):
        return ("dict", tuple((str(key), _plain(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_plain(item) for item in value))
    return (type(value).__name__, repr(value))


def _key(name, args, kwargs):
    bound = _functions[name][1].bind(*args, **kwargs)
    bound.apply_defaults()
    return name, _plain(dict(bound.arguments))


def looked_ahead(function):
    """Let ``ahead`` answer calls to this function."""
    name = function.__name__
    _functions[name] = function, inspect.signature(function)

    @wraps(function)
    def call(*args, **kwargs):
        if _finished:
            answer = _finished.pop(_key(name, args, kwargs), None)
            if answer is not None:
                worked, value = answer
                if not worked:
                    raise value
                return value
        return function(*args, **kwargs)
    call.answers_ahead = True
    return call


def _answer(request):
    name, args, kwargs = request
    try:
        return True, _functions[name][0](*args, **kwargs)
    except Exception as error:
        return False, error


def environment_digest(capture):
    return hashlib.sha256(json.dumps(capture.environment, sort_keys=True, default=str).encode()).hexdigest()


def _alone():
    from ..pipelines import _page_workers
    return _page_workers.worker_count() < 2 or multiprocessing.parent_process() is not None


def answers(requests):
    """``[_answer(request) for request in requests]``, sharing long batches with helpers."""
    from .. import workbench
    from ..pipelines import _page_workers
    waiting, results, quickest = deque(enumerate(requests)), [None] * len(requests), np.inf
    if _alone():
        return [_answer(request) for request in requests]

    # The first fit of all may also load its libraries, which no helper could have saved.
    loading = 0.0 if _finished_one else None

    def one_here():
        nonlocal quickest, loading
        index, request = waiting.popleft()
        started = time.perf_counter()
        results[index] = _answer(request)
        taken = time.perf_counter() - started
        quickest = min(quickest, taken)
        _page_workers.spend(taken)
        if loading is None:
            loading = taken
        elif loading:
            _page_workers.spend(min(0.0, taken - loading))
            loading = 0.0

    while waiting:
        one_here()
        if loading:
            continue
        _finished_one.add(True)
        needed = WORTH_SHARING if _page_workers.started() else max(WORTH_SHARING, WORTH_STARTING - _page_workers.spend(0))
        if len(waiting) > 1 and quickest * len(waiting) > needed:
            break
    if not waiting:
        return results
    sent = []
    with workbench.analysis_session() as capture:
        digest = environment_digest(capture)
        while waiting:
            future = _page_workers.offer(digest, _answer, waiting[0][1])
            if future is None:
                one_here()
            else:
                sent.append((*waiting.popleft(), future))
        for index, request, future in sent:
            try:
                worked, value = future.result()
            except _page_workers.Lost:
                worked = False
            results[index] = value if worked else _answer(request)
    return results


@contextmanager
def ahead(requests):
    """Answer these ``(function name, args, kwargs)`` calls inside the block."""
    from .. import workbench
    unique = {}
    for request in requests:
        if not hasattr(getattr(workbench, request[0]), "answers_ahead"):
            continue  # somebody has replaced this function; leave every call to them
        key = _key(*request)
        if key not in _finished:
            unique.setdefault(key, request)
    if len(unique) < 2:
        yield
        return
    mine = dict(zip(unique, answers(list(unique.values()))))
    _finished.update(mine)
    try:
        yield
    finally:
        for key in mine:
            _finished.pop(key, None)
