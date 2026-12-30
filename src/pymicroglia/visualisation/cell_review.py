"""Export linked interactive views of existing cell masks and measurements."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from itertools import chain
import re
import shutil
import tempfile

from ..figure_tables.cell_review_data import METHOD_VERSION, measurement_rows, prepare, sha256

ASSETS = Path(__file__).with_name("review_assets")
SCRIPTS = ("review.js", "changes.js", "sculpture.js", "cards.js", "barcode.js")


def code_fingerprint() -> str:
    """Fingerprint the actual preparation and browser code shipped together."""
    root = Path(__file__).resolve().parents[1]
    paths = [Path(__file__), root / "figure_tables/cell_review_data.py",
             root / "figure_tables/cell_review_geometry.py", root / "measure/mask_geometry.py",
             root / "measure/signal.py", root / "measure/cell_signal.py", root / "measure/mask_io.py"]
    paths.extend(sorted(ASSETS.glob("*")))
    digest = hashlib.sha256()
    for path in paths:
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _atomic_text(path: Path, content):
    """Write text, or an iterable of pieces of it, and only then put it in place."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.writelines([content] if isinstance(content, str) else content)
    temporary.replace(path)


_encode = json.JSONEncoder(separators=(",", ":"), allow_nan=False).encode


class _Kept:
    """Encoded observations put aside in a file until the page reaches them."""

    def __init__(self, file):
        self.file, self.end = file, 0

    def __call__(self, observation):
        start, text = self.end, _encode(observation).encode("ascii")
        self.file.write(text)
        self.end += len(text)
        return start, len(text)

    def read(self, place):
        self.file.seek(place[0])
        return self.file.read(place[1]).decode("ascii")


def _json_pieces(value, kept, within=()):
    """The JSON text of the payload in short pieces, as one encoding of it would read."""
    if within == ("frames",) or within[:1] == ("cells",) and within[2:] == ("observations",):
        yield "["
        for index, item in enumerate(value):
            yield ("," if index else "") + ("null" if item is None else _encode(item) if within == ("frames",)
                                              else kept.read(item))
        yield "]"
    elif isinstance(value, dict) and (not within or within[0] == "cells" and len(within) < 3):
        yield "{"
        for index, (key, item) in enumerate(value.items()):
            yield ("," if index else "") + _encode(key) + ":"
            yield from _json_pieces(item, kept, (*within, key))
        yield "}"
    else:
        yield _encode(value)


def cell_review(raw, labels, *, output, title=None, source_frame_offset=0,
                frame_interval_h=.5, display_lut="red", display_range=None) -> dict:
    """Write a portable offline browser review; leave inputs and identities intact.

    Output is a new .html file. Its sibling CSV and JSON receipt record original
    pixels, saved masks, native times and producer code. No denoising, missing-
    mask interpolation or ID assignment occurs. Labels[0] belongs to the raw
    frame at source_frame_offset.
    """
    target = Path(output).resolve()
    if target.suffix.lower() != ".html":
        raise ValueError("output must be an .html file")
    table = target.with_name(target.stem + "_measurements.csv")
    receipt_path = target.with_name(target.stem + "_review.json")
    if any(path.exists() for path in (target, table, receipt_path)):
        raise FileExistsError("review outputs already exist; choose a new output version")
    target.parent.mkdir(parents=True, exist_ok=True)
    estimated = max(64 * 1024 ** 2, 12 * (Path(raw).stat().st_size + Path(labels).stat().st_size))
    if shutil.disk_usage(target.parent).free < estimated:
        raise OSError(f"insufficient free space for review export; need {estimated} bytes")
    with tempfile.TemporaryFile(prefix="pymicroglia-review-") as file:
        return _write(target, table, receipt_path, _Kept(file), raw, labels, title=title,
                      source_frame_offset=source_frame_offset, frame_interval_h=frame_interval_h,
                      display_lut=display_lut, display_range=display_range)


def _write(target, table, receipt_path, kept, raw, labels, **options):
    payload = prepare(raw, labels, store=kept, **options)
    scripts = "\n".join((ASSETS / name).read_text(encoding="utf-8")
                        for name in SCRIPTS if (ASSETS / name).is_file())
    page = (ASSETS / "review.html").read_text(encoding="utf-8")
    replacements = {"CSS": (ASSETS / "review.css").read_text(encoding="utf-8"),
                    "DATA": (piece.replace("<", "\\u003c") for piece in _json_pieces(payload, kept)),
                    "JS": scripts + "\nwindow.CellReview.start();"}
    # Every second part is the name of a slot.
    parts = re.split(r"__CELL_REVIEW_(CSS|DATA|JS)__", page)
    page = chain.from_iterable([part] if index % 2 == 0 else [replacements[part]] if part != "DATA"
                               else replacements[part] for index, part in enumerate(parts))
    temporary_table = table.with_name(table.name + ".tmp")
    with temporary_table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("cell_id", "frame", "time_h", "mask_present",
                                                  "area_px", "integrated_density", "integrated_density_mean3"))
        writer.writeheader()
        count = 0
        for count, row in enumerate(measurement_rows(payload), 1):
            writer.writerow(row)
    temporary_table.replace(table)
    _atomic_text(target, page)
    receipt = {key: payload[key] for key in ("schema_version", "method_version", "title", "frame_count",
               "label_frame_count", "source_frame_offset", "frame_interval_h", "source_shape", "ids",
               "display", "sources", "source_sha256")}
    receipt.update({"status": "completed", "display_only": True, "code_sha256": code_fingerprint(),
                    "html": str(target), "table": str(table), "html_bytes": target.stat().st_size,
                    "html_sha256": sha256(target),
                    "table_sha256": hashlib.sha256(table.read_bytes()).hexdigest(), "table_rows": count,
                    "frame_indexing": "CSV is zero-based; review frame labels are one-based",
                    "measurements": "sum of original raw pixels and area inside saved labels; mean3 requires consecutive observations"})
    _atomic_text(receipt_path, json.dumps(receipt, indent=2) + "\n")
    return {"html": str(target), "table": str(table), "receipt": str(receipt_path),
            "frames": payload["frame_count"], "cells": len(payload["ids"]),
            "display_only": True, "method_version": METHOD_VERSION}
