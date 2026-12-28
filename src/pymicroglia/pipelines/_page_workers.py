"""Draw finished pipeline pages, and share long batches of fits, in helper processes.

A page arrives complete: its values, wording and renderer are already decided,
so drawing it depends on nothing else in the run. Helpers draw and save pages;
the calling process then files every ledger row itself, in page order.

A fit is a plain function of its inputs, so helpers return the same answer.
``PYMICROGLIA_PAGE_WORKERS`` sets the number of helpers. ``1`` does everything
in the calling process. Work that cannot be sent is done there too.
"""
from collections import deque
from concurrent.futures import Future
from contextlib import contextmanager
from functools import lru_cache
import os
import pickle
import queue
import subprocess
import sys
import threading

VARIABLE = "PYMICROGLIA_PAGE_WORKERS"
MOST = 8
#: The most memory one helper was seen to need, while auditing period methods.
HELPER_BYTES = 600 * 1024 ** 2
_BOOTSTRAP = ("import pickle,sys;sys.path[:]=pickle.load(sys.stdin.buffer);"
              "from pymicroglia.pipelines._page_workers import serve;serve(sys.argv[1]=='pages')")
_active = None


def _free_memory():
    try:
        import psutil
        return psutil.virtual_memory().available
    except Exception:
        return None


def worker_count():
    """Requested helpers, or up to eight using at most half the processors and half the free memory."""
    text = os.environ.get(VARIABLE, "").strip()
    if not text:
        free = _free_memory()
        room = MOST if free is None else free // (2 * HELPER_BYTES)
        return max(1, min(MOST, (os.cpu_count() or 1) // 2, room))
    if not text.isdigit() or int(text) < 1:
        raise ValueError(f"{VARIABLE} must be a whole number of at least 1, not {text!r}")
    return int(text)


def _send(stream, value):
    pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    stream.flush()


@lru_cache(maxsize=1)
def _drawing():
    import matplotlib
    matplotlib.use("Agg")
    from pymicroglia.pipelines import _saved_figures
    from pymicroglia.visualisation import _ledger, panels
    import reprofig  # noqa: F401  (loaded before the first page arrives)
    panels._applied("pyflash")
    return _saved_figures, _ledger


@lru_cache(maxsize=1)
def _fitting():
    """One provenance session for every fit this helper makes; the caller checks it again."""
    from pymicroglia import workbench
    from pymicroglia._workbench.ahead import environment_digest
    session = workbench.analysis_session()
    return session, environment_digest(session.__enter__())


def _draw(args, kwargs):
    saved_figures, ledger = _drawing()
    with ledger.held() as rows:
        saved_figures.save_page(*args, **kwargs)
    return rows


def _fit(digest, function, item):
    if _fitting()[1] != digest:
        raise ValueError("Helper software environment differs from the calling analysis.")
    return function(item)


def serve(pages=True):
    """The helper's loop: do each piece of work received until the caller closes the pipe."""
    source, target = sys.stdin.buffer, sys.stdout.buffer
    # Printed messages must not enter the reply stream.
    sys.stdout = sys.stderr
    _drawing() if pages else _fitting()
    while True:
        try:
            request = pickle.load(source)
        except EOFError:
            return
        try:
            answer = (True, (_draw if len(request) == 2 else _fit)(*request))
        except BaseException as error:
            answer = (False, error)
        try:
            blob = pickle.dumps(answer, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception:
            blob = pickle.dumps((False, RuntimeError(f"{type(answer[1]).__name__}: {answer[1]}")))
        target.write(blob)
        target.flush()


class Lost(RuntimeError):
    """A helper stopped before answering."""


class Pool:
    def __init__(self, count, pages=True):
        self.count, self.pages = count, pages
        self.owner = threading.get_ident()
        self.spent = 0.0
        self.waiting = queue.Queue(maxsize=count)
        self.threads = []
        self.processes = []

    def start(self):
        if self.threads:
            return
        flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        environment = {**os.environ, VARIABLE: "1"}
        for _ in range(self.count):
            self.processes.append(subprocess.Popen(
                [sys.executable, "-c", _BOOTSTRAP, "pages" if self.pages else "fits"], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=environment, **flags))
        for process in self.processes:
            thread = threading.Thread(target=self._feed, args=(process,), daemon=True)
            thread.start()
            self.threads.append(thread)

    def _feed(self, process):
        usable = True
        try:
            _send(process.stdin, list(sys.path))
        except OSError:
            usable = False
        while True:
            task = self.waiting.get()
            if task is None:
                return
            blob, future = task
            try:
                if not usable:
                    raise Lost("page helper is unavailable")
                process.stdin.write(blob)
                process.stdin.flush()
                future.set_result(pickle.load(process.stdout))
            except (OSError, EOFError, pickle.UnpicklingError, Lost) as error:
                usable = False
                future.set_exception(Lost(str(error)))
            except BaseException as error:
                future.set_exception(error)

    def submit(self, blob):
        self.start()
        future = Future()
        self.waiting.put((blob, future))
        return future

    def offer(self, blob):
        """Hand this over only if a helper can take it soon; ``None`` when all are busy."""
        self.start()
        future = Future()
        try:
            self.waiting.put_nowait((blob, future))
        except queue.Full:
            return None
        return future

    def close(self):
        for _ in self.threads:
            self.waiting.put(None)
        for thread in self.threads:
            thread.join()
        for process in self.processes:
            for stream in (process.stdin, process.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
        for process in self.processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


@contextmanager
def helpers(pages=True):
    """Keep one set of helpers for a whole run; nested calls share it."""
    global _active
    count = worker_count()
    if _mine() is not None and not started():
        _active.pages = _active.pages or pages
    if _active is not None or count < 2 or getattr(sys, "frozen", False) or not sys.executable:
        yield
        return
    _active = Pool(count, pages)
    try:
        yield
    finally:
        pool, _active = _active, None
        pool.close()


def _mine():
    """The open pool, unless another thread's run owns it and may close it at any time."""
    return _active if getattr(_active, "owner", threading.get_ident()) == threading.get_ident() else None


def started():
    return bool(getattr(_mine(), "threads", ()))


def spend(seconds):
    """Add to, and return, the time this run has spent on work its helpers could have done."""
    pool = _mine()
    if not isinstance(pool, Pool):
        return 0.0
    pool.spent += seconds
    return pool.spent


def offer(digest, function, item):
    """A future for ``function(item)`` in a helper, or ``None`` if the caller should do it."""
    pool = _mine()
    if pool is None:
        return None
    try:
        blob = pickle.dumps((digest, function, item), protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return None
    return pool.offer(blob)


def warm():
    """Start the helpers while the caller is still computing."""
    pool = _mine()
    if pool is not None:
        pool.start()


class Pages:
    """Save pages in order, handing them to helpers when a run has some."""

    def __init__(self):
        self.pending = deque()

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if kind is None:
            self._file(0)
        else:
            for _, _, future in self.pending:
                future.exception()
            self.pending.clear()

    def save(self, *args, **kwargs):
        from . import _saved_figures
        pool = _mine()
        blob = None
        if pool is not None:
            try:
                blob = pickle.dumps((args, kwargs), protocol=pickle.HIGHEST_PROTOCOL)
            except Exception:
                blob = None
        if blob is None:
            self._file(0)
            _saved_figures.save_page(*args, **kwargs)
            return
        self.pending.append((args, kwargs, pool.submit(blob)))

    def _file(self, keep):
        from . import _saved_figures
        from ..visualisation import _ledger
        while len(self.pending) > keep:
            args, kwargs, future = self.pending.popleft()
            try:
                finished, answer = future.result()
            except Lost:
                # The helper may have written part of this page before stopping.
                _saved_figures.save_page(*args, **{**kwargs, "overwrite": True})
                continue
            if not finished:
                raise answer
            _ledger.release(answer)
