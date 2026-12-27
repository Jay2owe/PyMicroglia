"""One open photon recording shared by several cell views."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from auto_organotypic import series


class _SharedRaw:
    """Keep one TIFF reader while several movie tiles are open together."""

    def __init__(self, path: Path):
        self.path = path
        self.lock = RLock()
        self.users = 0
        self.context = None
        self.opened = None

    @contextmanager
    def acquire(self):
        with self.lock:
            if self.users == 0:
                self.context = series.open_series(self.path)
                self.opened = self.context.__enter__()
            self.users += 1
        try:
            yield self.opened
        finally:
            with self.lock:
                self.users -= 1
                if self.users == 0:
                    self.context.__exit__(None, None, None)
                    self.context = self.opened = None
