"""What an agent may ask PyMicroglia to do.

Actions bind to their implementation by **dotted name**, not by callable, so the
registry imports before the science modules exist â€” the same reason PyFLASH's
plot registry holds strings. An action whose target cannot be resolved is
reported as *pending*: thirteen of them are today, and that number falls to zero
as the stages land. A half-ported package is then a visible state rather than a
surprise.

The registry is the kit's when ``analysis_kit`` is installed and a small local
stand-in when it is not, so ``describe`` answers either way.
"""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping

from . import catalogue
from ._optional import kit

__all__ = [
    "REGISTRY",
    "MODULES",
    "pending",
    "pending_reason",
    "seam_status",
    "resolve",
    "build_registry",
    "CLAIM_TEMPLATES",
    "NEEDS_A_CLAIM",
    "ClaimRequired",
    "claim_for",
    "require_claim",
]

#: Dotted prefix -> the module that provides it. Filled in as each stage lands;
#: an absent entry is what makes its actions pending.
MODULE_NAMES: tuple[str, ...] = (
    "registration",
    "filtering",
    "cosmic",
    "display",
    "segmentation",
    "roi",
    "scn_outline",
    "tracing",
    "controls",
    "rhythm",
    "simulation_rhythm",
    # The trace panel binds here, not under ``visualisation``: the drawing half
    # takes a finished table, and the half that builds one has to be allowed to
    # compute.
    "trace_tables",
    "visualisation.qc",
    "visualisation.overlays",
    "visualisation.cell_image_grid",
    "visualisation.cell_video_grid",
    "visualisation.cell_review",
    "ui.trace_review",
    "video.cell_cards",
    "publication",
    "video",
    "pipelines.dluc_single_cell",
    "pipelines.photon_imaging",
    # A seam: the module is here and its functions resolve, but the tracker
    # behind them is reached by a dotted name that does not, so its ``status``
    # is what says whether ``track`` is pending. See :func:`seam_status`.
    "tracking",
    "eligibility",
    # The measurement chassis (Motion port, stage 03): tracked labels in,
    # tables out. ``measure.contrasts`` is a seam of the same shape as
    # ``tracking``: its tests come from Circadian Workbench through the one
    # importer module the rhythm stage adds, and it is pending until then.
    "measure",
    "measure.pool",
    "measure.windows",
    "measure.contrasts",
    "measure.gaps",
    "states",
    "clustering",
    "figure_tables.actions",
    "figure_tables.film_action",
    'pipelines.rhythm_discovery',
    'pipelines.method_audit',
    'pipelines.measurement_relationships',
    'pipelines.behaviour_states',
    'pipelines.spatial_coordination',
    'pipelines.intervention_response',

)


class _Modules(dict):
    """Whichever science modules exist, each imported when it is first asked for.

    Looking up one action must not load the libraries of every other one.
    Reading the whole mapping imports them all. ``ImportError`` means "that
    stage has not landed yet" and leaves the module out. Anything else is a
    real fault in a module that does exist, and is allowed to propagate.
    """

    def __init__(self, names):
        super().__init__()
        self._waiting = dict.fromkeys(names)

    def _bring(self, name):
        if name in self._waiting:
            try:
                module = importlib.import_module(f"pymicroglia.{name}")
            except ImportError:
                module = None
            if name in self._waiting:
                del self._waiting[name]
                if module is not None:
                    super().__setitem__(name, module)

    def _all(self):
        for name in list(self._waiting):
            self._bring(name)
        return self

    def __contains__(self, name):
        self._bring(name)
        return super().__contains__(name)

    def __getitem__(self, name):
        self._bring(name)
        return super().__getitem__(name)

    def get(self, name, default=None):
        self._bring(name)
        return super().get(name, default)

    def __setitem__(self, name, module):
        self._waiting.pop(name, None)
        super().__setitem__(name, module)

    def __iter__(self):
        self._all()
        return super().__iter__()

    def __len__(self):
        self._all()
        return super().__len__()

    def keys(self):
        return dict.keys(self._all())

    def values(self):
        return dict.values(self._all())

    def items(self):
        return dict.items(self._all())


MODULES: dict[str, ModuleType] = _Modules(MODULE_NAMES)

FIX_HINT = (
    "Actions bind by dotted name to modules that arrive stage by stage. "
    "Pending actions are expected until their stage lands; regenerate the "
    "catalogue with tools/regenerate_catalogue.py."
)


class _LocalRegistry:
    """Enough of the kit's Registry to answer describe/discover without it.

    Deliberately small: it exists so a missing audit layer costs a run record
    and nothing else. Anything richer belongs in the kit, not here.
    """

    def __init__(self, project: str, version: str, modules: dict[str, ModuleType]):
        self.project = project
        self.version = version
        self.modules = modules
        self.actions = {entry["name"]: entry for entry in catalogue.actions()}
        self.params = {doc.name: doc for doc in catalogue.param_docs()}
        self.reference_dir = None
        self.fix_hint = FIX_HINT

    def names(self) -> list[str]:
        return sorted(self.actions)

    def __contains__(self, name: object) -> bool:
        return name in self.actions

    def spec(self, name: str) -> dict[str, Any]:
        return self.actions[name]

    def binds_to(self, name: str) -> str:
        return self.actions[name]["method"]

    def action_params(self, name: str) -> list[dict[str, Any]]:
        return catalogue.action_params(name)

    def resolve(self, name: str):
        return resolve(self.actions[name]["method"], self.modules)

    def undeclared_params(self) -> list[str]:
        declared = set(self.params)
        used = {p for entry in self.actions.values() for p in entry["params"]}
        return sorted(used - declared)


def seam_status(method: str,
                modules: dict[str, ModuleType] | None = None) -> tuple[str, str] | None:
    """What a seam module says about the target behind it, if it is one.

    A **seam** is a module of this package whose functions hand off to a
    dotted name outside it -- ``tracking`` to the Motion tracker -- so the
    function resolves while the work it fronts does not. Such a module
    declares ``status() -> ("ready", "") | ("pending", why)``, the shape
    Auto-Organotypic's chain uses for a missing instrument client, and the
    registry reads it so that ``describe`` and ``pending()`` report the
    action's true state rather than the seam's. Returns ``None`` for an
    ordinary module, which has no such thing to say.
    """
    module_name, _, _ = method.rpartition(".")
    module = (modules if modules is not None else MODULES).get(module_name)
    probe = getattr(module, "status", None) if module is not None else None
    if not callable(probe):
        return None
    answer = probe()
    if (isinstance(answer, tuple) and len(answer) == 2
            and answer[0] in ("ready", "pending")):
        return str(answer[0]), str(answer[1])
    return None


def pending_reason(method: str,
                   modules: dict[str, ModuleType] | None = None) -> str:
    """Why a target is pending, in one sentence; empty when it is not."""
    answer = seam_status(method, modules)
    if answer is not None:
        return answer[1] if answer[0] == "pending" else ""
    module_name, _, attribute = method.rpartition(".")
    module = (modules if modules is not None else MODULES).get(module_name)
    if module is None:
        return f"pymicroglia.{module_name} has not landed yet."
    if getattr(module, attribute, None) is None:
        return f"pymicroglia.{module_name} has no {attribute}."
    return ""


def resolve(method: str, modules: dict[str, ModuleType] | None = None):
    """The callable behind a dotted target, or ``None`` while it is pending.

    Pending is either the ordinary case -- the module or the attribute is not
    there -- or a seam whose own ``status`` says the target behind it does not
    resolve. Both are one answer here so every reader of the registry agrees.
    """
    module_name, _, attribute = method.rpartition(".")
    module = (modules if modules is not None else MODULES).get(module_name)
    if module is None:
        return None
    function = getattr(module, attribute, None)
    if function is None:
        return None
    answer = seam_status(method, modules)
    if answer is not None and answer[0] == "pending":
        return None
    return function


def live_defaults(action: str) -> dict[str, Any]:
    """The default each parameter of one action actually gets.

    The catalogue records what the protocol script this was copied from
    declared; the function records what runs. They agree almost everywhere and
    disagree in sixty-five places â€” ``run_controls`` searches 16-32 h where the
    engine searched 15-40, and one engine default is the *string* ``"3.0 / 8.0"``.

    ``describe`` is read by an agent immediately before it passes an argument,
    so it has to report what will happen. The catalogue stays the source for
    names, types, units and prose; only the number comes from the code.
    """
    from .recording import _signature_defaults

    merged = dict((catalogue.action(action) or {}).get("defaults") or {})
    merged.update(_signature_defaults(action))
    if action == "cell_image_grid" and merged.get("frame_crop") is None:
        # None is an internal sentinel; the grid resolves it to a fixed crop.
        merged["frame_crop"] = False
    return merged


def _bound_module(action: str) -> ModuleType | None:
    """The module the action's target lives in, or ``None`` while pending."""
    if action not in REGISTRY:
        return None
    function = REGISTRY.resolve(action)
    if function is None:
        return None
    import sys

    return sys.modules.get(getattr(function, "__module__", "") or "")


def live_choices(action: str) -> dict[str, list[Any]]:
    """The values a parameter of one action may take, where the code can say.

    A bound module may declare ``parameter_choices() -> {param: [values]}``;
    ``measure`` uses it to offer the registered module names for
    ``enabled_modules``. The catalogue's six-field rows cannot carry a list
    that only the code knows, so ``describe`` asks here and adds a
    ``choices`` entry to the row. Empty for every other action.
    """
    declared = {row["name"]: list(row["choices"])
                for row in catalogue.action_params(action) if "choices" in row}
    if REGISTRY.binds_to(action).startswith("figure_tables.actions."):
        from .visualisation.figures import load
        from . import workbench
        spec = load()[action]
        if spec.refits:
            methods = workbench.call("period_methods").data["methods"]
            declared["fit_method"] = [row["key"] for row in methods]
            declared["significance_method"] = [row["key"] for row in methods
                                               if row["gives_significance"]]
    module = _bound_module(action)
    probe = getattr(module, "parameter_choices", None) if module is not None else None
    if not callable(probe):
        return declared
    return {**declared, **{str(name): list(values) for name, values in dict(probe()).items()}}


def check_parameters(action: str, params: Mapping[str, Any]) -> list[str]:
    """Problems the bound module can see in an action's arguments before a run.

    A parameter name is checked by ``validate`` against the catalogue; what
    is *inside* a nested option group only the code can check. A bound
    module may declare ``check_parameters(params) -> [problem, ...]`` and
    ``validate`` reports what it says, so an unknown option under
    ``module_options`` is refused naming the module rather than discovered
    after the arguments have been assembled.
    """
    if action == 'cell_grid':
        from . import workbench
        from .figure_tables.cell_grid import validate_options
        from .visualisation.figures import load
        options = {option.name: option.default for option in load()[action].options}
        try:
            validate_options({**options, **params})
        except (ValueError, TypeError, KeyError, workbench.cw.WorkbenchError) as error:
            return [str(error)]
    module = _bound_module(action)
    probe = getattr(module, "check_parameters", None) if module is not None else None
    if not callable(probe):
        return []
    return [str(problem) for problem in probe(dict(params))]


def _project_registry(ak):
    """The kit's Registry, taught this project's per-action defaults.

    The kit's shared vocabulary deliberately carries none: one parameter name
    may honestly mean different values in different actions, and a shared entry
    holding one would misreport every other. PyMicroglia has both halves, so it
    merges them at the single accessor ``describe``, ``discover`` and the
    catalogue generator all read â€” rather than in three places that would drift.
    """

    class ProjectRegistry(ak.Registry):
        def action_params(self, action: str) -> list[dict[str, Any]]:
            # The gap action reuses familiar names for different input files.
            # Keep its action-specific requiredness and prose at the runner's
            # front door rather than falling back to the shared vocabulary.
            rows = (catalogue.action_params(action)
                    if action == "measure_missing_gaps"
                    else super().action_params(action))
            defaults = live_defaults(action)
            for row in rows:
                if row["name"] in defaults:
                    row["default"] = defaults[row["name"]]
            return rows

        def resolve(self, action: str):
            # Through this module's :func:`resolve`, not the kit's, so a seam
            # whose target is missing is pending here as it is everywhere
            # else in the package.
            return resolve(self.binds_to(action), self.modules)

    return ProjectRegistry


def build_registry(reference_dir=None):
    """The kit's Registry when it is installed, otherwise the local stand-in.

    ``reference_dir`` is where the generated action catalogue lives. Only the
    skill's runner passes one â€” it is what lets ``discover`` report an action
    nobody documented, and the package itself has no docs folder to point at.
    """
    from . import __version__

    ak = kit()
    if ak is None:
        return _LocalRegistry("pymicroglia", __version__, MODULES)

    registry = _project_registry(ak)(
        "pymicroglia",
        version=__version__,
        params=list(catalogue.param_docs()),
        reference_dir=reference_dir,
        fix_hint=FIX_HINT,
    )
    # Assigned rather than passed: the kit copies what it is given, which would import every module.
    registry.modules = MODULES
    covered = _covered_functions()
    for entry in catalogue.actions():
        registry.add(entry["name"], ak.ActionSpec(
            summary=entry["summary"],
            method=entry["method"],
            mutates=bool(entry.get("mutates")),
            destructive=bool(entry.get("destructive")),
            params=tuple(entry["params"]),
            covers=covered.get(entry["name"], ()),
        ))
    return registry


def _covered_functions() -> dict[str, "_Covers"]:
    """Which public functions each action is the agent-facing route to.

    The first action alphabetically of a module carries the claim to every
    public function there. Which action does so does not matter to any reader;
    that the module is covered at all does.
    """
    by_module: dict[str, list[str]] = {}
    for entry in catalogue.actions():
        by_module.setdefault(str(entry["method"]).rpartition(".")[0], []).append(entry["name"])
    return {min(actions): _Covers(name) for name, actions in by_module.items()}


class _Covers(Sequence):
    """Which public functions one action is the agent-facing route to.

    Read from the module when somebody looks, so it cannot rot: a module is
    covered by the actions bound to it, and every public function in that
    module is a step inside one of them. ``segmentation.somata_by_prominence``
    is not a thing to call: it is part of what ``segment`` does.

    This is what stops ``discover`` reporting a hundred helpers as "a public
    function nobody exposed". What stays live is the check that matters: an
    action bound to a name that has since moved.
    """

    def __init__(self, module_name):
        self._module_name, self._found = module_name, None

    def _names(self):
        if self._found is None:
            module = MODULES.get(self._module_name)
            # Functions only. A dataclass in the same module is a return type, not
            # something an action could be the route to, and claiming to cover one
            # makes the kit look for a function by that name and not find it.
            self._found = () if module is None else tuple(sorted(
                name for name in dir(module)
                if not name.startswith("_")
                and inspect.isfunction(getattr(module, name, None))
                and getattr(getattr(module, name), "__module__", "") == module.__name__))
        return self._found

    def __getitem__(self, index):
        return self._names()[index]

    def __len__(self):
        return len(self._names())

    def __eq__(self, other):
        return self._names() == (other._names() if isinstance(other, _Covers) else other)

    def __hash__(self):
        return hash(self._names())

    def __repr__(self):
        return repr(self._names())


REGISTRY = build_registry()


def pending() -> list[str]:
    """Actions declared but not yet backed by a resolvable target."""
    return [name for name in REGISTRY.names() if REGISTRY.resolve(name) is None]


# ------------------------------------------------------------------- the claim
class ClaimRequired(ValueError):
    """This action concludes something, and only a person can say what."""


#: One sentence saying what a run was meant to show, per action. A **template**,
#: not a default: it is filled in when the run happens and it names the file, so
#: a search for a recording's name finds every run that touched it.
#:
#: These are the mechanical actions â€” the ones whose point is the file that comes
#: out. "Cleaned the spikes out of MCG_04" is the whole of what that run meant,
#: and making somebody retype it would turn the field into boilerplate, which is
#: the failure this is guarding against rather than the one it looks like.
CLAIM_TEMPLATES: dict[str, str] = {
    "register": "registered {source} so its frames sit still enough to measure",
    "register_three_channel":
        "registered the three channels of {source} against its phase image",
    "export_registered_stack":
        "exported {source} registered and cropped, with no unmixing",
    "remove_cosmic_rays": "cleaned the cosmic-ray spikes out of {source}",
    "remove_static_background":
        "display copy of {source} with the static background taken off",
    "display_filter":
        "display copy of {source} that keeps the background visible",
    "background": "read the off-tissue background level of {source}",
    "automatic_scn_outline":
        "drew the accepted automatic SCN outline on {source}",
    "export_roi": "wrote {source}'s objects out as a Fiji RoiSet",
    "extract_traces":
        "took one ring-subtracted trace per object out of {source}",
    "unmix": "unmixed {source}'s signal channel from its autofluorescence",
    "red_only_video": "red-only video of {source}",
    "composite_video": "timestamped red/green composite video of {source}",
    "three_channel_imaging_video": "timestamped green/red video of {source}",
    "stack_to_mp4": "video of {source} at its stated experimental rate",
    "trace_panel": "trace panel drawn from {source}",
    "registration_figure": "checked the registration applied to {source}",
    "cosmic_ray_preview": "checked what cosmic-ray removal replaced in {source}",
    "channel_figure": "checked which channel is which in {source}",
    "frames_figure": "checked the first, middle and last frames of {source}",
    "cell_overlay": "checked the segmented objects against {source}'s pixels",
    "roi_overlay": "checked the stored regions against the frame they were "
                   "drawn on in {source}",
    "publication_workbook":
        "combined the ReproFig evidence for {source} into a publication workbook",
    "measure": "measured every configured module over {source}",
    "measure_missing_gaps": "measured eligible missing-cell frames from {source} without changing tracking",
    "cell_eligibility": "audited which tracked identities from {source} may enter each downstream output",
    "tracked_cell_video": "drew tracked-cell outlines over the original photons from {source}",
    "tracked_cell_image": "drew tracked-cell outlines over one original-photon frame from {source}",
    "cell_review": "exported linked interactive views of the saved cell masks from {source}",
    "trace_review_create": "set up the trace review for {source}",
    "trace_review_import": "imported an older trace grid into the trace review {source}",
    "trace_review_suggest": "suggested cells for Jamie to include or exclude in the trace review {source}",
    "trace_review_handoff": "read the trace review decisions handed off from {source}",
    "mask_change_map": "mapped measured changes in the saved cell masks from {source}",
    "cell_time_sculpture": "plotted observed cell outlines through time from {source}",
    "tracking_tower": "drew saved identities through stacked snapshot planes from {source}",
    "cell_trace_card": "plotted an original cell image and its measured traces from {source}",
    "recording_barcode": "plotted saved cell measurements across native frames from {source}",
    "cell_card_video": "rendered synchronized original cell images and measured traces from {source}",
    "cell_image_grid": "drew a cell-centred image grid from {source}",
    "cell_video_grid": "drew a cell-centred movie grid from {source}",
    "pool": "pooled every movie's tables in {source}",
    "window": "re-rolled the summaries of {source} inside its declared windows",
}

# Display actions record what was drawn, without inventing a biological finding.
CLAIM_TEMPLATES.update({
    entry["name"]: "drew " + entry["summary"] + " from {source}"
    for entry in catalogue.actions()
    if entry["method"].startswith("figure_tables.actions.")
})
CLAIM_TEMPLATES["follow"] = "reviewed accepted cell identities from {source}"


#: Actions that conclude something, where no template can be honest. Which
#: objects are cells, whether a trace is rhythmic, whether a decoy beat the
#: signal â€” a run of one of these was made to find something out, and the only
#: person who knows what is the one who started it. These refuse an empty claim
#: at the front door, where a refusal costs nothing.
#:
#: ``bioluminescence`` and ``three_channel_imaging`` are pipelines rather than
#: registered actions; they record runs all the same, so they are listed here.
NEEDS_A_CLAIM: frozenset[str] = frozenset({'rhythm_discovery', 'method_audit', 'measurement_relationships', 'behaviour_states', 'spatial_coordination', 'intervention_response',
    "states", "cluster",
    "segment",
    "measure_expanded_outlines",
    "measure_fixed_apertures",
    "run_controls",
    "test_rhythm",
    # A variant tests rhythmicity under new settings; the agent says why.
    "trace_review_variant",
    "test_simulation_rhythm",
    # Which pixels are which cell, across time: the same kind of conclusion
    # as ``segment``, made over the whole recording.
    "track",
    # A declared comparison is a hypothesis; the run was made to test it.
    "contrasts",
    "dluc_single_cell",
    "photon_imaging",
    "bioluminescence",
    "three_channel_imaging",
})


def _source_name(params: Mapping[str, Any] | None) -> str:
    """The recording's name, as a person would say it out loud.

    ``trace_panel`` is the one action with no ``source``: it draws from finished
    trace tables. Its claim should still name one of them, because the claim is
    what the index searches and a row reading "trace panel drawn from the stack"
    is a row nobody can find.
    """
    params = params or {}
    raw = str(params.get("source") or "").strip()
    if not raw:
        tables = params.get("input_csvs") or ()
        raw = str(next(iter(tables), "") if not isinstance(tables, str)
                  else tables).strip()
    if not raw:
        # The measurement actions read a run folder, or a list of movies:
        # name the folder, or the first movie's stem and how many follow.
        raw = str(params.get("run_dir") or params.get("run") or params.get("analysis_config") or "").strip()
    if not raw:
        movies = params.get("movies") or ()
        if movies and not isinstance(movies, str):
            first = next(iter(movies), None)
            stem = (first.get("stem") if isinstance(first, Mapping)
                    else getattr(first, "stem", None))
            if stem:
                rest = len(movies) - 1
                return f"{stem}" + (f" and {rest} more movie(s)" if rest else "")
    if not raw:
        return "the stack"
    name = Path(raw.replace("\\", "/")).name or raw
    lowered = name.lower()
    for suffix in (".ome.tif", ".ome.tiff"):
        if lowered.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem or name


def claim_for(action: str, claim: str = "",
              params: Mapping[str, Any] | None = None) -> tuple[str, bool]:
    """The claim to record, and whether one is still owed.

    A claim the caller wrote always wins. Otherwise a mechanical action fills in
    its template and an interpretive one records nothing and says so, rather
    than restating its own summary â€” a thousand rows all reading "segment cells
    by soma prominence" is a thousand rows nobody can skim.
    """
    text = str(claim or "").strip()
    if text:
        return text, False
    template = CLAIM_TEMPLATES.get(action, "")
    if not template:
        return "", True
    return template.replace("{source}", _source_name(params)), False


def require_claim(action: str, claim: str = "") -> None:
    """Refuse, before anything runs, a run that owes a claim and has none."""
    if str(claim or "").strip() or action not in NEEDS_A_CLAIM:
        return
    raise ClaimRequired(
        f"{action} needs a claim: one sentence saying what this run is meant to "
        "show. It concludes something, so no wording generated from the action "
        "itself would be true. Pass claim=\"...\", or --claim \"...\" on the "
        "command line."
    )
