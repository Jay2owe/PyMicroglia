"""Make several videos of one recording at the same time."""
from __future__ import annotations

from contextvars import copy_context

from .._threads import calculating_threads


def at_once(videos: int, bytes_each: int | None) -> int:
    """How many to make together, using at most half the free memory.

    ``PYMICROGLIA_PAGE_WORKERS=1`` makes them one after another.
    """
    from ..pipelines import _page_workers
    if bytes_each is None:   # nobody knows how much memory a video needs
        return 1
    count = min(int(videos), _page_workers.worker_count())
    free = _page_workers._free_memory()
    if free is not None:
        count = min(count, int(free // (2 * max(1, int(bytes_each)))))
    return max(1, count)


def side_by_side(make, items, *, bytes_each: int | None) -> list:
    """``[make(item) for item in items]``, results in order.

    Each video is made in a copy of the caller's context, so settings and
    records held there apply to it as they would in a plain loop.
    """
    items = list(items)
    count = at_once(len(items), bytes_each)
    if count < 2:
        return [make(item) for item in items]
    with calculating_threads(count) as pool:
        waiting = [pool.submit(copy_context().run, make, item) for item in items]
        return [one.result() for one in waiting]
