"""Threads that calculate exactly as the calling thread does."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np


def _number_rules():
    read = getattr(np, "_get_promotion_state", None)
    return None if read is None else read()


def _follow(rules):
    if rules is not None:
        np._set_promotion_state(rules)


def calculating_threads(count: int) -> ThreadPoolExecutor:
    """A pool whose threads use the caller's rules for mixing number types.

    In NumPy 2.1.0 and 2.1.1 a new thread starts with the older rules, so a
    single-precision value times 0.1 becomes double precision there, and only there.
    """
    return ThreadPoolExecutor(max_workers=count, initializer=_follow, initargs=(_number_rules(),))
