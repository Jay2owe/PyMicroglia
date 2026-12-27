"""A full-duration moving-cell video using Auto-Organotypic's video grid."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from auto_organotypic import video_grid
from auto_organotypic.render.outlines import (DEFAULT_COLOUR,
                                              DEFAULT_OPACITY,
                                              DEFAULT_WIDTH_PX)

from ..measure.signal import DEFAULT_LIGHT_MEASURE
from .cell_tiles import cell_tiles
from .cell_selection import select_cell_tiles
from .cell_display import prepare_cell_display


def cell_video_grid(raw, labels, *, output_dir=None, output_name=None,
                    overwrite: bool = False,
                    source_frame_offset: int = 0,
                    crop_basis: str = "largest_cell", crop: str = "tight",
                    crop_rectangle_px: tuple[int, int] | None = None,
                    fill_tile: bool = True,
                    tile_size_px: int | None = None,
                    clamp_to_frame: bool = True,
                    trace_channel: int = 1,
                    light_measure: str = DEFAULT_LIGHT_MEASURE,
                    max_trace_gap_h: float = 4.0,
                    missing_centre: str = "interpolate",
                    centre_smoothing_frames: int = 5,
                    centre_deadband_fraction: float = 0.05,
                    centre_method: str = "mask",
                    show_outline: bool = True,
                    outline_colour: Any = DEFAULT_COLOUR,
                    outline_width_px: int = DEFAULT_WIDTH_PX,
                    outline_opacity: float = DEFAULT_OPACITY,
                    show_motion_trails: bool = False,
                    trail_frames: int = 4,
                    trail_opacity: float = 0.65,
                    mask_style: str = "outline",
                    mask_opacity: float = 0.35,
                    display_filter: str | Mapping[str, Any] | None = None,
                    scale_bar: bool = True,
                    um_per_px: float | None = None,
                    scale_bar_um: float | None = None,
                    significant_period_only: bool = False,
                    period_recipe: Mapping[str, Any] | str | Path | None = None,
                    period_decisions: Mapping[int | str, Mapping[str, Any]] | None = None,
                    max_gap_frames: int | None = None,
                    max_missing_frames: int | None = None,
                    max_missing_fraction: float | None = None,
                    display_options: Mapping[str, Any] | None = None,
                    **video_options) -> dict[str, Any]:
    """Play every requested source frame with each cell centred in its tile.

    The labels are the selected videos eligibility view. By default every
    cell follows the same original source-frame clock; explicit alignment,
    playback, labels, contrast and encoding options go to the shared renderer.
    The default is a purple photon ramp, top-left names, and cyan outlines
    from the observed mask. Pass ``show_outline=False`` to hide them.
    ``mask_style='fill'`` tints the observed cell with ``mask_opacity``.
    Motion trails are off by default. Set ``show_motion_trails=True`` to show
    the previous four observed positions with older segments dimmer, or
    change ``trail_frames`` to choose how many previous frames to show.
    Display filtering is off by default; enlargement uses nearest source pixels.
    ``display_filter={'method': 'a104'}`` explicitly filters rendered full frames;
    cell traces and period tests still use original photons.
    ``centre_smoothing_frames`` steadies only the crop path. It does not alter
    the tracked masks, photon values or source-frame timing. Zero disables it.
    ``centre_deadband_fraction`` holds the crop until its target has moved
    more than this share of the tile's short side, then follows only the
    excess; zero disables the deadband.
    Optional quality limits and ``significant_period_only`` select cells
    before the largest-cell crop is sized; the default keeps every identity.
    Scale bars use micrometres when calibrated, otherwise source pixels.
    Each cell keeps one crop sized to its largest observed mask extent across
    the recording. Near image edges the crop moves inward without resizing.
    """
    video_options = {**dict(display_options or {}), **video_options}
    fill_tile = video_options.pop("fill_tile", fill_tile)
    tile_size_px = video_options.pop("tile_size_px", tile_size_px)
    clamp_to_frame = video_options.pop("clamp_to_frame", clamp_to_frame)
    video_options.setdefault("scale_bar", scale_bar)
    if um_per_px is not None:
        video_options.setdefault("um_per_px", um_per_px)
    if scale_bar_um is not None:
        video_options.setdefault("scale_bar_um", scale_bar_um)
    source_um_per_px = video_options.pop("um_per_px", None) if fill_tile else None
    crop_size_px = video_options.pop("crop_size_px", None)
    if crop_rectangle_px is not None:
        if crop_size_px is not None:
            raise ValueError("give crop_size_px or crop_rectangle_px, not both")
        crop_size_px = crop_rectangle_px
    video_options.setdefault("overwrite", overwrite)
    missing_centre = video_options.pop("missing_centre", missing_centre)
    centre_smoothing_frames = video_options.pop("centre_smoothing_frames",
                                                 centre_smoothing_frames)
    centre_deadband_fraction = video_options.pop("centre_deadband_fraction",
                                                  centre_deadband_fraction)
    centre_method = video_options.pop("centre_method", centre_method)
    show_outline = video_options.pop("show_outline", show_outline)
    outline = video_options.pop("outline", show_outline)
    outline_colour = video_options.pop("outline_colour", outline_colour)
    outline_width_px = video_options.pop("outline_width_px", outline_width_px)
    outline_opacity = video_options.pop("outline_opacity", outline_opacity)
    show_motion_trails = video_options.pop("show_motion_trails", show_motion_trails)
    trail_frames = video_options.pop("trail_frames", trail_frames)
    trail_opacity = video_options.pop("trail_opacity", trail_opacity)
    mask_style = video_options.pop("mask_style", mask_style)
    mask_opacity = video_options.pop("mask_opacity", mask_opacity)
    display_filter = video_options.pop("display_filter", display_filter)
    video_options.setdefault("lut", "dluc_purple")
    selected, selection = None, None
    if (significant_period_only or period_recipe is not None or
            period_decisions is not None or
            max_gap_frames is not None or max_missing_frames is not None or
            max_missing_fraction is not None):
        candidates = cell_tiles(
            raw, labels, source_frame_offset=source_frame_offset,
            frame_interval_h=video_options.get("frame_interval_h"),
            crop_basis="own_cell", trace_channel=trace_channel,
            light_measure=light_measure)
        selected, selection = select_cell_tiles(
            candidates, raw=raw, significant_period_only=significant_period_only,
            period_recipe=period_recipe, period_decisions=period_decisions,
            max_gap_frames=max_gap_frames,
            max_missing_frames=max_missing_frames,
            max_missing_fraction=max_missing_fraction)
    display_raw, a104_range, display_report = prepare_cell_display(
        raw, display_filter)
    if a104_range is not None:
        video_options.setdefault("display_range", a104_range)
    tiles = cell_tiles(
        raw, labels, source_frame_offset=source_frame_offset,
        frame_interval_h=video_options.get("frame_interval_h"),
        display_raw=display_raw,
        include_identities=selected,
        crop_basis=crop_basis, crop=crop, crop_size_px=crop_size_px,
        fill_tile=fill_tile, display_size_px=tile_size_px,
        clamp_to_frame=clamp_to_frame,
        um_per_px=source_um_per_px,
        pixel_scale_bar=bool(video_options["scale_bar"]),
        trace_channel=trace_channel, light_measure=light_measure,
        missing_centre=missing_centre,
        centre_smoothing_frames=centre_smoothing_frames,
        centre_deadband_fraction=centre_deadband_fraction,
        centre_method=centre_method,
        outline=outline, outline_colour=outline_colour,
        outline_width_px=outline_width_px,
        outline_opacity=outline_opacity,
        show_motion_trails=show_motion_trails,
        trail_frames=trail_frames, trail_opacity=trail_opacity,
        mask_style=mask_style,
        mask_opacity=mask_opacity, unavailable_label="NO MASK")
    if display_raw is not None and tiles:
        video_options.setdefault("frame_interval_h",
                                 tiles[0].provenance["frame_interval_h"])
    align = video_options.get("align", "start")
    if isinstance(align, str) and align.strip().lower() in (
            "best", "onset", "peak", "trough"):
        prepared = []
        for tile in tiles:
            times, values = (np.asarray(one, float) for one in tile.trace)
            known = np.flatnonzero(np.isfinite(values))
            if known.size < 4:
                raise ValueError(f"{tile.name} has no trace for phase alignment")
            interval = float(np.median(np.diff(times)))
            missing = np.flatnonzero(~np.isfinite(values))
            # The phase detector is the upstream one. Only short internal
            # tracking gaps may be bridged in its display-only trace.
            if any(index < known[0] or index > known[-1] for index in missing):
                raise ValueError(f"{tile.name} has an unobserved recording edge; choose align='start' or a shorter window")
            if missing.size:
                groups = np.split(missing, np.flatnonzero(np.diff(missing) > 1) + 1)
                if any(len(group) * interval > float(max_trace_gap_h)
                       for group in groups):
                    raise ValueError(f"{tile.name} has a tracking gap too long for phase alignment")
            filled = np.interp(np.arange(len(values)), known, values[known])
            prepared.append(replace(tile, trace=(times, filled),
                                    provenance={**tile.provenance,
                                                "interpolated_trace_frames":
                                                [int(one) for one in missing]}))
        tiles = prepared
    report = video_grid.stack_to_video_grid(
        tiles, output_dir=output_dir, output_name=output_name, **video_options)
    report["cell_grid"] = {
        "source": str(Path(raw)),
        "labels": (str(Path(labels)) if isinstance(labels, (str, Path))
                   else "in_memory"),
        "cell_identities": [tile.key for tile in tiles],
        "source_frame_offset": int(source_frame_offset),
        "crop_basis": crop_basis if crop_size_px is None else "pixels",
        "crop": crop if crop_size_px is None else None,
        "crop_size_px": list(crop_size_px) if crop_size_px is not None else None,
        "fill_tile": bool(fill_tile),
        "tile_size_px": tile_size_px,
        "clamp_to_frame": bool(clamp_to_frame),
        "clock": "original source frame order" if align == "start" else str(align),
        "missing_centre": missing_centre,
        "centre_smoothing_frames": centre_smoothing_frames,
        "centre_deadband_fraction": float(centre_deadband_fraction),
        "centre_method": centre_method,
        "outline": bool(outline),
        "outline_colour": (list(outline_colour) if not isinstance(outline_colour, str)
                           else outline_colour),
        "outline_width_px": int(outline_width_px),
        "outline_opacity": float(outline_opacity),
        "show_motion_trails": bool(show_motion_trails),
        "trail_frames": int(trail_frames),
        "trail_opacity": float(trail_opacity),
        "mask_style": mask_style if outline else "none",
        "mask_opacity": float(mask_opacity),
        "scale_bar_units": (tiles[0].provenance["scale_bar_units"]
                            if tiles else "none"),
        "display_filter": display_report,
        "selection": selection,
    }
    return report
