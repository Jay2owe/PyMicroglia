"""Record rendered figures in the shared artefact ledger."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

_held = ContextVar("held_ledger_rows", default=None)


@contextmanager
def held():
    """Collect ledger rows instead of filing them; the caller files them later."""
    rows = []
    token = _held.set(rows)
    try:
        yield rows
    finally:
        _held.reset(token)


def release(rows):
    """File collected rows in the order they were collected."""
    for name, args, kwargs in rows:
        {"record": record, "supporting": supporting}[name](*args, **kwargs)


def supporting(path, *, key, sources, settings):
    """File one supporting table beside its figure."""
    from .. import store, __version__
    rows = _held.get()
    if rows is not None:
        rows.append(("supporting", (path,), {"key": key, "sources": sources, "settings": settings}))
        return
    store.claim("figure", store.collection(sources), {**settings, "table": key},
                path=path, display_only=True, method_version=__version__)


def record(figures, table, *, sources, settings, claim, artefacts=(), notes=(), drawn=None):
    from .. import store, __version__
    from .bundle import _artefact_rows
    from auto_organotypic.store.ledger import ledger_path
    rows = _held.get()
    if rows is not None:
        rows.append(("record", (figures, table), {"sources": sources, "settings": settings, "claim": claim,
                     "artefacts": tuple(artefacts), "notes": list(notes), "drawn": drawn}))
        return ledger_path(Path(table).parent)
    files = [Path(row["path"]) for row in sources if row.get("exists")]
    # A figure drawn directly from in-memory data is reproducible from its CSV.
    source = store.collection(files or [table], path=str(Path(table).parent))
    extra = {"table": Path(table).name, "sources": sources, "claim": claim,
             "notes": list(notes), "drawn": drawn,
             "artefacts": _artefact_rows(artefacts)}
    for path in figures:
        store.claim("figure", source, {**settings, "output": Path(path).name},
                    path=path, method_version=__version__, display_only=True, extra=extra)
    return ledger_path(Path(table).parent)
