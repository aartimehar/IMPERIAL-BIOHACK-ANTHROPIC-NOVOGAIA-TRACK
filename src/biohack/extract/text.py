"""Find and read the text on a plot: tick numbers, peak labels, headers.

Text is found by our own segmentation and then read one snippet at a time
with Tesseract, a local OCR engine. Nothing here touches the network.

Segmenting ourselves, rather than handing Tesseract the whole figure,
matters because the figure is mostly not text: sticks cut through labels,
leader lines run between them, and some labels are rotated by 90 degrees.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytesseract

from biohack.extract.geometry import Panel, _runs

# Text strokes are at least this dark. Leader lines are lighter and drop out.
TEXT_INK = 0.5
# Snippets are scaled so their text is about this tall before OCR.
OCR_TEXT_HEIGHT = 44
NUMERIC_CHARACTERS = "0123456789."
# Where installers put Tesseract without adding it to PATH.
_TESSERACT_LOCATIONS = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    "/opt/homebrew/bin/tesseract",
    "/usr/local/bin/tesseract",
)


def _locate_tesseract() -> None:
    """Point pytesseract at the Tesseract program.

    Tesseract is a system program, not a Python package, so `uv sync` cannot
    install it. `TESSERACT_CMD` overrides the search; otherwise PATH is used,
    then the usual install locations.
    """
    override = os.environ.get("TESSERACT_CMD")
    if override:
        pytesseract.pytesseract.tesseract_cmd = override
    elif shutil.which("tesseract") is None:
        for location in _TESSERACT_LOCATIONS:
            if Path(location).exists():
                pytesseract.pytesseract.tesseract_cmd = location
                break


_locate_tesseract()  # at import, so worker processes are configured too


def require_tesseract() -> None:
    """Stop with instructions if Tesseract is missing.

    Without this check every image would fail one by one and the run would
    end by writing an MGF of empty spectra.
    """
    try:
        pytesseract.get_tesseract_version()
    except pytesseract.TesseractNotFoundError:
        sys.exit(
            "Tesseract OCR was not found. Install it (see README.md, 'Setup') "
            "or set TESSERACT_CMD to the full path of the tesseract program."
        )


@dataclass(frozen=True)
class TextBox:
    """A snippet of text on the image, before or after reading."""

    left: int
    top: int
    right: int  # exclusive
    bottom: int  # exclusive
    rotated: bool = False  # True when the text reads bottom-to-top
    text: str = ""

    @property
    def centre_x(self) -> float:
        return (self.left + self.right - 1) / 2

    @property
    def centre_y(self) -> float:
        return (self.top + self.bottom - 1) / 2

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


def erase_vertical_lines(darkness: np.ndarray, min_length: int) -> np.ndarray:
    """Return a copy with long vertical lines (sticks, axes) whited out.

    Where a line cuts through a letter, the letter's stroke is kept: a
    removed pixel is restored if there is text ink just left and right of the
    line on the same row.
    """
    ink = (darkness > TEXT_INK).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(3, min_length)))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel).astype(bool)
    if not lines.any():
        return darkness.copy()

    # Widen slightly to take the anti-aliased edges of each line with it.
    widened = cv2.dilate(lines.astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
    remaining = ink.astype(bool) & ~widened
    reach = np.ones((1, 9), np.uint8)
    left_ink = cv2.dilate(remaining.astype(np.uint8), reach, anchor=(8, 0)).astype(bool)
    right_ink = cv2.dilate(remaining.astype(np.uint8), reach, anchor=(0, 0)).astype(bool)
    crossing = widened & left_ink & right_ink

    cleaned = darkness.copy()
    cleaned[widened & ~crossing] = 0.0
    return cleaned


def erase_horizontal_lines(darkness: np.ndarray, min_length: int) -> np.ndarray:
    """Return a copy with long horizontal lines (axes, frames) whited out."""
    ink = (darkness > TEXT_INK).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, min_length), 1))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, kernel)
    lines = cv2.dilate(lines, np.ones((3, 1), np.uint8)).astype(bool)
    cleaned = darkness.copy()
    cleaned[lines] = 0.0
    return cleaned


def estimate_text_height(darkness: np.ndarray, panel: Panel) -> int:
    """Return the height in pixels of a digit, measured on the tick numbers."""
    thickness = panel.baseline_bottom - panel.baseline_top + 1
    strip_top = panel.baseline_bottom + 1 + 2 * thickness
    strip = darkness[strip_top : strip_top + (panel.right - panel.left) // 6, panel.left : panel.right]
    ink = (strip > TEXT_INK).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    heights = [
        stats[i, cv2.CC_STAT_HEIGHT]
        for i in range(1, count)
        if stats[i, cv2.CC_STAT_HEIGHT] > 2.2 * thickness + 3  # skip tick marks, dots
    ]
    if not heights:
        return max(8, darkness.shape[1] // 90)
    # Tick numbers sit on the first text row; lower rows may be axis titles.
    return int(np.percentile(heights, 60))


def find_text_boxes(
    darkness: np.ndarray,
    region: tuple[int, int, int, int],
    text_height: int,
    allow_rotated: bool = True,
) -> list[TextBox]:
    """Segment a cleaned region into text snippets.

    `region` is (left, top, right, bottom). Characters that stack into a tall
    narrow column are rotated labels; the rest are joined along rows into
    horizontal snippets.
    """
    left, top, right, bottom = region
    ink = (darkness[top:bottom, left:right] > TEXT_INK).astype(np.uint8)
    if not ink.any():
        return []

    # Drop specks and anything far too big to be a character.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    for i in range(1, count):
        w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
        keep[i] = max(w, h) <= 3.0 * text_height and stats[i, cv2.CC_STAT_AREA] >= 2
    ink = keep[labels].astype(np.uint8)

    gap = max(2, round(0.42 * text_height))
    boxes = []
    used = np.zeros_like(ink, dtype=bool)

    # Rotated snippets first: a tall, narrow column of stacked characters.
    # (A single rotated digit is wider than tall, so taken alone it would
    # pass for a short horizontal word.)
    for x, y, w, h in _joined_boxes(ink, join_x=1, join_y=gap) if allow_rotated else []:
        if h >= 2.2 * w and 0.45 * text_height <= w <= 2.2 * text_height:
            boxes.append(TextBox(left + x, top + y, left + x + w, top + y + h, rotated=True))
            used[y : y + h, x : x + w] = True

    # Horizontal snippets: what is left, joined along the row.
    leftover = ink * (~used)
    for x, y, w, h in _joined_boxes(leftover, join_x=gap, join_y=1):
        if w >= 1.4 * h and 0.45 * text_height <= h <= 2.2 * text_height:
            boxes.append(TextBox(left + x, top + y, left + x + w, top + y + h))
            used[y : y + h, x : x + w] = True

    # Single characters on their own (panel letters such as "a").
    leftover = ink * (~used)
    for x, y, w, h in _joined_boxes(leftover, join_x=gap, join_y=1):
        if 0.4 * text_height <= h <= 2.2 * text_height and w <= 1.6 * h:
            boxes.append(TextBox(left + x, top + y, left + x + w, top + y + h))
    return boxes


def _joined_boxes(ink: np.ndarray, join_x: int, join_y: int) -> list[tuple[int, int, int, int]]:
    """Bounding boxes of ink after closing gaps of `join_x` / `join_y` pixels."""
    kernel = np.ones((2 * join_y - 1, 2 * join_x - 1), np.uint8)
    joined = cv2.dilate(ink, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    boxes = []
    for i in range(1, count):
        ys, xs = np.nonzero((labels == i) & (ink > 0)) if count < 400 else _tight(labels, ink, stats, i)
        if xs.size == 0:
            continue
        boxes.append((int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    return boxes


def _tight(labels: np.ndarray, ink: np.ndarray, stats: np.ndarray, i: int):
    """Ink coordinates of one joined component, searched inside its own box."""
    x, y, w, h = (stats[i, k] for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    window = (labels[y : y + h, x : x + w] == i) & (ink[y : y + h, x : x + w] > 0)
    ys, xs = np.nonzero(window)
    return ys + y, xs + x


def read_box(darkness: np.ndarray, box: TextBox, numeric: bool = False) -> str:
    """OCR one snippet and return its text (empty string if unreadable)."""
    pad = max(2, box.height // 6 if not box.rotated else box.width // 6)
    top, bottom = max(0, box.top - pad), min(darkness.shape[0], box.bottom + pad)
    left, right = max(0, box.left - pad), min(darkness.shape[1], box.right + pad)
    snippet = darkness[top:bottom, left:right]
    if box.rotated:
        snippet = cv2.rotate(snippet, cv2.ROTATE_90_CLOCKWISE)

    scale = OCR_TEXT_HEIGHT / max(1, snippet.shape[0] - 2 * pad)
    scale = float(np.clip(scale, 0.5, 8.0))
    snippet = cv2.resize(snippet, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    page = (255 * (1.0 - np.clip(snippet, 0, 1))).astype(np.uint8)
    page = cv2.copyMakeBorder(page, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=255)

    config = "--psm 7 --oem 1"
    if numeric:
        config += f" -c tessedit_char_whitelist={NUMERIC_CHARACTERS}"
    return pytesseract.image_to_string(page, config=config).strip()
