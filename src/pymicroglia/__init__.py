"""PyMicroglia — microglial imaging analysis.

Registration, filtering, segmentation, tracing and figures for microglial
bioluminescence time-lapses, over a keyed artefact store that makes re-analysis
cheap: the expensive steps write what they *derived* — transforms, masks,
labels, traces — and a changed parameter misses the cache on its own.

Self-contained by rule. This package depends on nothing in
``Protocols/Analysis``: those scripts and macros are sources it was copied from,
never things it imports, calls or edits. It also imports ``analysis_kit``
softly, so a missing audit layer costs a run record and never a result.

Import stays cheap on purpose — reading a parameter block must not pull in a
scientific stack — so the science modules are imported on use, not here.
"""

from __future__ import annotations

#: 0.2.0 is the release in which the longitudinal machinery left. Anything
#: below it carries its own registration, cosmic-ray rule and artefact
#: store, so the two cannot be mixed in one environment.
__version__ = "0.10.0"

#: The project this package's artefacts belong to, claimed before anything can
#: reach the store. The store moved to Auto-Organotypic on 2026-08-24 along with the
#: rest of the longitudinal machinery, and it takes its location from whichever
#: project claims it. These are the values this package always used, so an
#: existing ``PixelStore`` goes on being found and nothing rebuilds.
#:
#: ``only_if_unset`` is the important half. A single process holds both
#: packages — an SCN run reaches in here for the single-cell trace stage — and
#: if importing this module moved the store, that run's artefacts would land in
#: the wrong project and its own earlier stages would stop resolving. First
#: claim wins, so whoever is driving keeps the store.
PROJECT_FOLDER_NAME = "Microglia Project"

from auto_organotypic import config as _auto_organotypic_config     # noqa: E402

_auto_organotypic_config.use_project(
    start=__file__,
    projects=[PROJECT_FOLDER_NAME],
    store_env=["PYMICROGLIA_STORE"],
    index_env=["PYMICROGLIA_INDEX"],
    decisions_env=["PYMICROGLIA_DECISIONS"],
    cache_gb_env=["PYMICROGLIA_CACHE_GB"],
    cache_dirname="pymicroglia",
    producer="pymicroglia",
    only_if_unset=True,
)

# Preserve the public facade without building every scientific action registry
# just to open an image or read a parameter. The owning module still provides
# each object, including exceptions and classes (no wrappers or duplicate types).
_PUBLIC_MODULES = {
    "_optional", "catalogue", "config", "imagej", "io", "metadata", "params",
    "recording", "publication", "results", "series", "store",
}
_PUBLIC_OBJECTS = {
    "run_cell_period_pipeline": "tracing",
    **dict.fromkeys(("ChannelMap", "Metadata", "Window", "assign_channels", "usable_window"), "metadata"),
    "capture": "recording",
    **dict.fromkeys(("Series", "open_series"), "series"),
    "test_simulation_rhythm": "simulation_rhythm",
    **dict.fromkeys(("describe", "discover", "doctor", "validate"), "knowledge"),
    **dict.fromkeys(("ParamBlock", "ParamDoc", "harvest", "harvest_many", "parameter_name"), "params"),
    **dict.fromkeys(("REGISTRY", "ClaimRequired", "pending"), "registry"),
    **dict.fromkeys(("Batch", "Recording"), "results"),
    **dict.fromkeys(("ActionInvalid", "ActionPending", "run_action", "run_recorded"), "run"),
}


def __getattr__(name):
    import importlib
    module = name if name in _PUBLIC_MODULES else _PUBLIC_OBJECTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    loaded = importlib.import_module(f"{__name__}.{module}")
    value = loaded if name in _PUBLIC_MODULES else getattr(loaded, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))

def demo_data():
    """Return 48 hourly frames, a cell mask and its local background ring."""
    import numpy as np
    y, x = np.ogrid[:32, :32]
    r2 = (x - 16)**2 + (y - 16)**2
    cell = r2 <= 25
    ring = (r2 >= 49) & (r2 <= 100)
    signal = 20 + 5 * np.cos(2 * np.pi * np.arange(48) / 24)
    frames = 7 + signal[:, None, None] * cell
    return frames.astype(np.float32), cell, ring


__all__ = [
    "demo_data",
    "run_cell_period_pipeline",
    "test_simulation_rhythm",
    "__version__",
    # parameters
    "ParamBlock",
    "ParamDoc",
    "harvest",
    "harvest_many",
    "parameter_name",
    # what an agent may run
    "REGISTRY",
    "describe",
    "discover",
    "doctor",
    "validate",
    "pending",
    "run_action",
    "run_recorded",
    "ActionPending",
    "ActionInvalid",
    "ClaimRequired",
    "capture",
    # ReproFig publication and carrier operations
    "publication",
    # the artefact store
    "store",
    # the results of a run, without its pixels
    "Recording",
    "Batch",
    "results",
    # the pixels
    "Series",
    "open_series",
    "Metadata",
    "ChannelMap",
    "Window",
    "assign_channels",
    "usable_window",
    "io",
    "metadata",
    "series",
    # submodules
    "params",
    "recording",
    "imagej",
    "catalogue",
    "config",
    "_optional",
]
