"""Unicode (Turkish) text drawing for OpenCV frames.

cv2.putText only knows ASCII Hershey glyphs, so "Çukur" or "Çıkarım" cannot be drawn
with it. Text is rendered once with Pillow + a TrueType font into a cached alpha mask and
pasted into the frame, which keeps per-frame cost negligible on the live path. If no
TrueType font is found the renderer falls back to cv2 with an ASCII transliteration.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

_FONT_CANDIDATES = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/Library/Fonts/Arial.ttf",
)
_ASCII_FALLBACK = str.maketrans("çÇğĞıİöÖşŞüÜ", "cCgGiIoOsSuU")


def find_font_path() -> str | None:
    override = os.environ.get("ROADGUARD_FONT")
    for candidate in ((override,) if override else ()) + _FONT_CANDIDATES:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


@lru_cache(maxsize=8)
def _font(path: str, size: int):  # noqa: ANN202
    from PIL import ImageFont

    return ImageFont.truetype(path, size)


@lru_cache(maxsize=1024)
def _text_mask(text: str, path: str, size: int) -> np.ndarray:
    """Alpha mask (float32 0..1, HxW) of `text`; tight to the font's line box."""
    from PIL import Image, ImageDraw

    font = _font(path, size)
    ascent, descent = font.getmetrics()
    width = max(1, int(np.ceil(font.getlength(text))))
    img = Image.new("L", (width, ascent + descent), 0)
    ImageDraw.Draw(img).text((0, 0), text, font=font, fill=255)
    return np.asarray(img, dtype=np.float32) / 255.0


@lru_cache(maxsize=1024)
def _text_patch(
    text: str,
    path: str,
    size: int,
    bg_bgr: tuple[int, int, int],
    fg_bgr: tuple[int, int, int],
) -> np.ndarray:
    """Pre-composited uint8 BGR patch: text over a solid background (label boxes are solid)."""
    alpha = _text_mask(text, path, size)[:, :, None]
    bg = np.array(bg_bgr, dtype=np.float32)
    fg = np.array(fg_bgr, dtype=np.float32)
    patch = (bg * (1.0 - alpha) + fg * alpha).round().astype(np.uint8)
    patch.setflags(write=False)
    return patch


class TextRenderer:
    """Draws filled label boxes with white Unicode text onto BGR frames in place."""

    def __init__(self, font_path: str | None = None) -> None:
        self._path = font_path if font_path is not None else find_font_path()

    @property
    def unicode_capable(self) -> bool:
        return self._path is not None

    def measure(self, text: str, size: int) -> tuple[int, int]:
        """(width, height) of the rendered text in pixels."""
        if self._path is None:
            scale = size / 30.0
            (w, h), base = cv2.getTextSize(
                text.translate(_ASCII_FALLBACK), cv2.FONT_HERSHEY_SIMPLEX, scale, 1
            )
            return w, h + base
        mask = _text_mask(text, self._path, size)
        return mask.shape[1], mask.shape[0]

    def draw_label(
        self,
        canvas: np.ndarray,
        text: str,
        origin: tuple[int, int],
        *,
        size: int,
        bg_bgr: tuple[int, int, int],
        fg_bgr: tuple[int, int, int] = (255, 255, 255),
        pad: tuple[int, int] = (6, 3),
    ) -> tuple[int, int, int, int]:
        """Draw `text` on a filled box whose top-left is `origin` (clamped into the frame).

        Returns the drawn box (x1, y1, x2, y2).
        """
        height, width = canvas.shape[:2]
        text_w, text_h = self.measure(text, size)
        box_w, box_h = text_w + 2 * pad[0], text_h + 2 * pad[1]
        x1 = max(0, min(origin[0], width - box_w))
        y1 = max(0, min(origin[1], height - box_h))
        x2, y2 = min(width, x1 + box_w), min(height, y1 + box_h)
        cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), bg_bgr, cv2.FILLED)

        tx, ty = x1 + pad[0], y1 + pad[1]
        if self._path is None:
            scale = size / 30.0
            (_, th), base = cv2.getTextSize(
                text.translate(_ASCII_FALLBACK), cv2.FONT_HERSHEY_SIMPLEX, scale, 1
            )
            cv2.putText(
                canvas,
                text.translate(_ASCII_FALLBACK),
                (tx, ty + th),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                fg_bgr,
                1,
                cv2.LINE_AA,
            )
            return x1, y1, x2, y2

        patch = _text_patch(text, self._path, size, tuple(bg_bgr), tuple(fg_bgr))
        mh = min(patch.shape[0], height - ty)
        mw = min(patch.shape[1], width - tx)
        if mh > 0 and mw > 0:
            canvas[ty : ty + mh, tx : tx + mw] = patch[:mh, :mw]
        return x1, y1, x2, y2
