"""The scale bar in the corner of an enlarged cell crop, in original pixels."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=4096)
def _pixel_bar(height: int, width: int, source_width_px: int):
    """The pixels a scale bar replaces and their colours, or None if any is see-through."""
    black, white = (_paint_source_pixel_bar(np.full((height, width, 3), level, np.uint8), source_width_px)
                    for level in (0, 255))
    solid = (black == white).all(axis=2)
    if ((black != 0).any(axis=2) & ~solid).any() or ((white != 255).any(axis=2) & ~solid).any():
        return None
    return solid, black[solid]


def _draw_source_pixel_bar(rgb: np.ndarray, source_width_px: int) -> np.ndarray:
    """Label a length in original pixels after the cell crop is resized."""
    pixels = np.asarray(rgb, dtype=np.uint8)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        return _paint_source_pixel_bar(rgb, source_width_px)
    bar = _pixel_bar(*pixels.shape[:2], source_width_px)
    if bar is None:
        return _paint_source_pixel_bar(rgb, source_width_px)
    where, colours = bar
    if not len(colours):
        return rgb
    out = pixels.copy()
    out[where] = colours
    return out


def _paint_source_pixel_bar(rgb: np.ndarray, source_width_px: int) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8)).copy()
    width, height = image.size
    if width < 35 or height < 25:
        return rgb
    target = max(1.0, 0.3 * source_width_px)
    exponent = math.floor(math.log10(target))
    length_source = max(
        value * 10 ** power
        for power in range(exponent - 2, exponent + 1)
        for value in (1, 2, 5)
        if value * 10 ** power <= target
    )
    length = max(1, round(length_source * width / source_width_px))
    if length > width - 12:
        return rgb
    label = f"{length_source:g} px"
    painter = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    box = painter.textbbox((0, 0), label, font=font)
    x2, y = width - 6, height - 7
    x1 = x2 - length
    tx = max(3, x2 - (box[2] - box[0]))
    painter.rectangle((min(tx, x1) - 3, y - 17, x2 + 3, y + 4),
                      fill=(0, 0, 0))
    painter.text((tx, y - 16), label, font=font, fill=(255, 255, 255))
    painter.line((x1, y, x2, y), fill=(255, 255, 255), width=2)
    return np.asarray(image)
