"""Draw seven image checks from simulated channels and trajectories."""
import os
from pathlib import Path
import sys
import numpy as np
import pandas as pd

folder = Path("image_practice").resolve()
folder.mkdir(exist_ok=True)
os.environ["PYMICROGLIA_STORE"] = str(folder / "cache")
sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
from tests_support import two_channel_stack
from pymicroglia import registration, cosmic, store, roi, trace_tables
from pymicroglia.visualisation import qc, overlays

stack = two_channel_stack(folder, frames=8)
frames = {"frame": [1,2,3], "shift_x_px": [0,1.5,-.5], "shift_y_px": [0,-2,.25],
          "residual_x_px": [0,.02,.01], "residual_y_px": [0,-.03,0],
          "residual_magnitude_px": [0,.036,.01], "phase_peak_quality": [1,.94,.97]}
store.put(registration.REGISTRATION_STAGE, stack, {"synthetic": True}, kind="table",
          value=frames, name="registration_shifts_and_qc", output_dir=folder / "out",
          method_version=registration.METHOD_VERSIONS["reference"])
events = {"frame_zero_based":[0,5,5,5,2], "frame_one_based":[1,6,6,6,3],
          "grown_area_px":[3,9,11,7,4]}
store.put(f"{cosmic.COSMIC_STAGE}_events", stack, {"synthetic": True}, kind="table",
          value=events, name="cosmic_ray_events", output_dir=folder / "out",
          method_version=cosmic.METHOD_VERSION)
labels = np.zeros((120,120),np.int32)
labels[38:44,38:44] = 1
labels[78:82,73:77] = 2
polygon = roi.Polygon(name="Region", x=[30.,60.,60.,30.], y=[30.,30.,70.,70.])
hours = np.arange(72., 96., .25)
data = {"hours": hours}
for cell in range(1,13):
    signal = np.sin((hours-cell)*2*np.pi/24) + .2*np.cos(hours*cell)
    for label, values in {"raw":500+30*signal,"processed":100+6*signal,
                          "baseline":np.full_like(hours,100),"dFF":.06*signal}.items():
        data[f"cell_{cell}_{label}"] = values
traces = folder / "traces.csv"
pd.DataFrame(data).to_csv(traces,index=False)

qc.registration_figure(stack, output_dir=folder, output_name="registration_figure")
qc.cosmic_ray_preview(stack, output_dir=folder, output_name="cosmic_ray_preview")
qc.channel_figure(stack, output_dir=folder, output_name="channel_figure", channels="dluc=0,struct=1")
qc.frames_figure(stack, output_dir=folder, output_name="frames_figure", channels="dluc=0,struct=1")
overlays.cell_overlay(stack, output_dir=folder, output_name="cell_overlay", labels=labels, candidates=[2])
overlays.roi_overlay(stack, output_dir=folder, output_name="roi_overlay", polygons=[polygon])
trace_tables.trace_panel(traces, output_path=str(folder / "trace_panel.png"))
