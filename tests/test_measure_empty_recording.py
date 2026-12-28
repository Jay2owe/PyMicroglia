"""One recording without a tracked cell must not stop the others being measured."""
import json

import numpy as np
import tifffile

from pymicroglia.pipelines import _auto_microglia_support as support


def _recording(folder, stem, labels):
    raw = np.full(labels.shape, 100, np.uint16) + labels * 50
    tifffile.imwrite(folder / f"{stem}_raw.tif", raw.astype(np.uint16), photometric="minisblack")
    tifffile.imwrite(folder / f"{stem}_labels.tif", labels, photometric="minisblack")
    return ({"measurement_raw": str(folder / f"{stem}_raw.tif"), "measurement_raw_sha256": None, "frame_interval_min": 30.0},
            {"labels": str(folder / f"{stem}_labels.tif"), "source_frame_offset": 0, "sha256": {}})


def test_an_empty_recording_is_recorded_and_the_next_one_is_measured(tmp_path):
    cell = np.zeros((4, 40, 40), np.uint16); cell[:, 15:25, 15:25] = 1
    prepared, tracking = {}, {}
    for stem, labels in (("empty", np.zeros_like(cell)), ("full", cell)):
        prepared[stem], tracking[stem] = _recording(tmp_path, stem, labels)
    inputs = tmp_path / "inputs.json"; inputs.write_text(json.dumps({"prepared": prepared}))
    out = support._measure_tracked(tracking, {"outputs": {"motion_inputs": str(inputs)}}, tmp_path / "o", modules=("intensity",))
    assert out["empty"] == {"status": "no tracked cells", "folder": None}
    assert out["full"]["folder"] and "status" not in out["full"]
