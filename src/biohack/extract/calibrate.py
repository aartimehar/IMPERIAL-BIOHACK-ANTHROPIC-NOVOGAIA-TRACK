"""Turn pixel columns into m/z.

The axis is linear, so calibration is a straight line. It is fitted twice:
first from the tick numbers under the axis, which gives a rough scale, and
then from the peak labels, which are printed to 3-5 decimals and sit on
known sticks, which gives a much finer one.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Calibration:
    """m/z = slope * column + intercept."""

    slope: float
    intercept: float

    def mz(self, column: float) -> float:
        return self.slope * column + self.intercept

    def column(self, mz: float) -> float:
        return (mz - self.intercept) / self.slope


def fit_from_ticks(columns: list[float], values: list[float]) -> Calibration | None:
    """Fit a line through (tick column, tick number) pairs, ignoring misreads.

    OCR sometimes misreads a tick number, so every pair of ticks proposes a
    line and the line that the most ticks agree with wins.
    """
    points = sorted(zip(columns, values))
    if len(points) < 2:
        return None
    xs = np.array([p[0] for p in points])
    ys = np.array([p[1] for p in points])

    best_inliers = None
    for i, j in combinations(range(len(points)), 2):
        if xs[i] == xs[j]:
            continue
        slope = (ys[j] - ys[i]) / (xs[j] - xs[i])
        if slope <= 0:
            continue
        intercept = ys[i] - slope * xs[i]
        # A tick agrees if it is within 3 pixels of where the line puts it.
        inliers = np.abs(slope * xs + intercept - ys) <= 3 * slope
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best_inliers = inliers
    if best_inliers is None or best_inliers.sum() < 2:
        return None
    slope, intercept = np.polyfit(xs[best_inliers], ys[best_inliers], 1)
    return Calibration(float(slope), float(intercept))


def refine_from_labels(
    rough: Calibration, columns: list[float], values: list[float]
) -> Calibration:
    """Refit the line through (stick column, label m/z) pairs.

    Falls back to the rough calibration unless there are enough labelled
    sticks, spread widely enough, for the new fit to be trustworthy.
    """
    xs, ys = np.asarray(columns, float), np.asarray(values, float)
    if xs.size < 3 or np.ptp(xs) < 0.25 * abs(rough.column(ys.max()) - rough.column(ys.min()) + 1):
        return rough
    keep = np.ones(xs.size, dtype=bool)
    for _ in range(3):  # drop labels that sit off the line, then refit
        if keep.sum() < 3 or np.ptp(xs[keep]) == 0:
            return rough
        slope, intercept = np.polyfit(xs[keep], ys[keep], 1)
        residual_px = np.abs(slope * xs + intercept - ys) / abs(slope)
        keep = residual_px <= max(1.0, 2.5 * np.median(residual_px[keep]))
    # A refit that disagrees wildly with the ticks is a bad set of labels.
    if not 0.97 <= slope / rough.slope <= 1.03:
        return rough
    return Calibration(float(slope), float(intercept))
