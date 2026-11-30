"""How far to trust one extraction, judged from the figure itself.

The extractor has no answer key for a figure someone uploads, so this
checks the reading against the image it came from:

* **Missed sticks.** Ink columns standing on the x-axis that no extracted
  peak accounts for. Each one is probably a peak the reader dropped.
* **Calibration.** Whether the m/z axis was fitted at all, from what, and
  how well the printed peak labels agree with it.
* **Tick numbers.** How many of the axis numbers OCR could read.

The checks combine into a 0-100 score and a grade, with each deduction
stated in words. It is a screening heuristic for deciding which figures
need a human to look, not a measured accuracy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from biohack.extract.geometry import INK, Panel
from biohack.extract.pipeline import _nearest_stick

GOOD = 80  # score at or above: "good"
CHECK = 50  # score at or above: "check"; below: "poor"

# A column of ink standing on the axis must be at least this tall to count
# as a stick: as a share of the panel's height, and in pixels.
MIN_STICK_SHARE = 0.03
MIN_STICK_PX = 5
# Ink this close to the full panel height is a frame or grid line, not a peak.
FULL_HEIGHT_SHARE = 0.97
# Columns this close to the panel's sides are its frame.
FRAME_MARGIN_PX = 3
# A printed label this far (RMS, Da) from the fitted axis means the pixel
# scale is off: unlabelled peaks will be misplaced by about as much. Pixel
# positions are good to about a tenth of a dalton, so less is not a fault.
LABEL_RMS_POOR = 0.15


@dataclass
class Deduction:
    points: int
    reason: str


def missed_sticks(darkness: np.ndarray, panel: Panel, sticks: list) -> list[dict]:
    """Stick-shaped ink on the axis that no extracted stick explains.

    Returns one entry per missed stick: its column, and its height in pixels.
    """
    top, bottom = int(panel.top), int(panel.baseline_top)
    left, right = int(panel.left) + FRAME_MARGIN_PX, int(panel.right) - FRAME_MARGIN_PX
    if bottom - top < 8 or right - left < 8:
        return []

    # Row 0 is the row just above the axis line; read upwards from there.
    ink = (darkness[top:bottom, left:right] > INK)[::-1]
    panel_height = ink.shape[0]
    runs = np.where(ink.all(axis=0), panel_height, np.argmin(ink, axis=0))
    tall_enough = max(MIN_STICK_PX, MIN_STICK_SHARE * panel_height)
    stick_like = (runs >= tall_enough) & (runs < FULL_HEIGHT_SHARE * panel_height)

    explained = np.zeros(stick_like.size, bool)
    for stick in sticks:
        lo = max(0, math.floor(stick.x_low) - 1 - left)
        hi = min(explained.size, math.ceil(stick.x_high) + 2 - left)
        if hi > lo:
            explained[lo:hi] = True

    missed = []
    column = 0
    while column < stick_like.size:
        if not stick_like[column]:
            column += 1
            continue
        start = column
        while column < stick_like.size and stick_like[column]:
            column += 1
        if not explained[start:column].any():
            missed.append(
                {
                    "x": left + (start + column - 1) / 2,
                    "height": int(runs[start:column].max()),
                    "top_row": bottom - int(runs[start:column].max()),
                }
            )
    return missed


def assess(trace: dict, darkness: np.ndarray | None) -> dict:
    """Score one extraction from its trace (see `extract_image(trace=...)`)."""
    panels = trace.get("panels") or []
    readings = trace.get("readings") or []
    deductions: list[Deduction] = []
    missed_by_panel: list[list[dict]] = []

    if not panels:
        return _result(0, [Deduction(100, "No plot axis was found, so nothing could be read.")], [])

    calibration = trace.get("calibration")
    if calibration is None:
        return _result(
            0,
            [Deduction(100, "The m/z axis couldn't be calibrated: neither tick numbers nor peak labels were readable.")],
            [[] for _ in panels],
        )

    if trace.get("calibration_source") == "label positions":
        deductions.append(Deduction(10, "No tick numbers were read; the m/z scale comes from peak labels alone."))

    ticks = trace.get("ticks") or []
    read = trace.get("tick_readings") or []
    if ticks and len(read) < 0.5 * len(ticks):
        deductions.append(Deduction(10, f"Only {len(read)} of {len(ticks)} axis numbers could be read."))

    residuals = []
    for sticks, labels, _ in readings:
        for label in labels:
            stick = _nearest_stick(sticks, calibration.column(label.value))
            if stick is not None:
                residuals.append(label.value - calibration.mz(stick.x))
    if residuals:
        rms = math.sqrt(sum(r * r for r in residuals) / len(residuals))
        if rms > LABEL_RMS_POOR:
            points = min(25, int(10 + 100 * (rms - LABEL_RMS_POOR)))
            deductions.append(Deduction(points, f"Printed labels sit {rms:.3f} Da (RMS) off the fitted axis."))

    found = 0
    missed_total = 0
    for panel, (sticks, _, _) in zip(panels, readings):
        missed = missed_sticks(darkness, panel, sticks) if darkness is not None else []
        missed_by_panel.append(missed)
        found += len(sticks)
        missed_total += len(missed)
    if found == 0:
        deductions.append(Deduction(60, "No peaks were found on the axis."))
    elif missed_total:
        share = missed_total / (found + missed_total)
        points = min(50, round(100 * share))
        if points:
            deductions.append(
                Deduction(points, f"{missed_total} stick-shaped mark{'s' if missed_total > 1 else ''} on the axis "
                          f"{'were' if missed_total > 1 else 'was'} not read as peaks ({share:.0%} of what's drawn).")
            )

    score = max(0, 100 - sum(d.points for d in deductions))
    out = _result(score, deductions, missed_by_panel)
    out["peaks_found"] = found
    out["peaks_missed"] = missed_total
    out["label_rms_da"] = math.sqrt(sum(r * r for r in residuals) / len(residuals)) if residuals else None
    return out


def grade(score: int) -> str:
    return "good" if score >= GOOD else "check" if score >= CHECK else "poor"


def _result(score: int, deductions: list[Deduction], missed: list[list[dict]]) -> dict:
    return {
        "score": int(score),
        "grade": grade(score),
        "issues": [{"points": d.points, "reason": d.reason} for d in deductions],
        "missed": missed,
    }
