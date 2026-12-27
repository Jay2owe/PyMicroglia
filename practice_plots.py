"""Build synthetic inputs for the plot guide from a PyMicroglia source download."""
from pathlib import Path
import importlib
import shutil
import sys


def prepare_plot(name, directory="practice"):
    """Return a saved synthetic run suitable for the named plot example."""
    from pymicroglia.visualisation.figures import get_figure
    from pymicroglia.visualisation.figures import figure_plans
    from tests.test_motion_parity import FROZEN_RUN
    from tests.test_figures_final_ports import Contacts, Daily, SupportedClocks
    from pymicroglia.figure_tables.saved import Tables
    import numpy as np
    import pandas as pd

    spec = get_figure(name)
    key = spec.key
    base = Path(directory).resolve()
    base.mkdir(exist_ok=True, parents=True)
    if spec.saved:
        if key == "spatial_coordination_samples":
            from tests.test_coordination_samples import fixture, run_request
            target = base / "samples"
            target.mkdir(exist_ok=True)
            if not list(target.rglob("figure-plans.json")):
                request, paths = fixture(target)
                result = run_request(request, paths, target / "pipeline",
                                     presentation={"overview": {"views": ["samples"]}})
                if not result.successful:
                    raise ValueError("The synthetic coordination comparison failed")
        else:
            family = "rhythm" if spec.family == "rhythms" else spec.family
            target = base / family
            from tests.pipelines.invoke import invoke
            if not target.exists():
                demo = importlib.import_module(f"tests.pipelines.{family}.demo")
                demo.prepare(target)
            requests = {"rhythm": "discovery", "coordination": "supported-request"}
            jobs = ([(target / case, "request") for case in ("responses", "timing", "rhythms")]
                    if family == "intervention" else [(target, requests.get(family, family))])
            for folder, request in jobs:
                output = folder / "pipeline"
                if not list(output.rglob("figure-plans.json")):
                    invoke(["pipeline", str(folder / "run"), "--request", str(folder / (request + ".json")),
                            "--presentation", str(folder / "presentation.json"), "--out", str(output)],
                           check=True)
        for file in sorted(target.rglob("figure-plans.json")):
            plans = figure_plans(file.parent)
            if any(row["figure"].replace("-", "_") == key for row in plans.values()):
                return file.parent
        raise ValueError(f"No page for {key} in {target}")

    if key == "state_histories":
        from pymicroglia.states.demo import create_demo, StateOptions, run_states
        run = base / "states"
        if not (run / "manifest.json").exists():
            create_demo(base / "state-input")
            options = StateOptions(candidate_states=(1, 2, 3, 4), initializations=3,
                stability_repeats=3, snapshot_features=("cell_frame|{}|area_px|value",
                "cell_frame|{}|solidity|value"), outlier_fraction=0, persistence_surrogates=3,
                rhythms={"period_min_hours": 3, "period_max_hours": 30}, dynamic_min_cluster_size=3)
            run_states(base / "state-input", run, options)
        return run

    tables = {}
    if key in {"own_clock_composite", "clock_face", "second_verse", "phase_compass", "independence_map"}:
        tables = {k: SupportedClocks().table(k) for k in ("rhythms", "coupling")}
    elif key in {"rhythm_strength", "active_span"}:
        rows = Daily().table("rhythms")
        rows["metric"] = rows.metric.replace({"area": "area_px", "signal": "corrected_mean"})
        tables["rhythms"] = rows
    elif key == "contact_ledger":
        tables = {k: Contacts().table(k + ".csv") for k in ("contacts", "cell_summary")}
    elif key == "neighbour_coordination":
        frame = Tables(FROZEN_RUN, "parity_A1").table("cell_frame")
        cell = frame[frame.identity == 1].copy()
        rng = np.random.default_rng(42)
        tables["cell_frame"] = pd.concat([
            cell.assign(identity=j, soma_x=15+10*(j%4), soma_y=20+12*(j//4),
                        corrected_mean=np.sin(cell.hours/3+j//2)+rng.normal(0, .05, len(cell)))
            for j in range(1, 9)])
    elif key == "whole_slice_trace":
        rng, hours = np.random.default_rng(7), np.arange(240) * 0.5
        light = "corrected_expanded_integrated_density"
        tables["cell_frame"] = pd.concat([pd.DataFrame({
            "identity": j, "frame_index": np.arange(240), "hours": hours,
            light: 2000 * j + 250 * j * np.cos(2 * np.pi * (hours - j) / 24) + rng.normal(0, 60 * j, 240),
            "centroid_x": 12.0 * j, "centroid_y": 30.0}) for j in range(1, 9)])
    if not tables:
        return FROZEN_RUN
    run = base / key
    if not run.exists():
        shutil.copytree(FROZEN_RUN, run)
        for name, table in tables.items():
            table.to_csv(run / "parity_A1" / "tables" / (name + ".csv"), index=False)
    return run
