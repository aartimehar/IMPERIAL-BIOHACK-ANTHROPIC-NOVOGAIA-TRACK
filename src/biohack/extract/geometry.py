"""Locate the plot axes, split stacked images into panels, and find x ticks.

Everything here works on a "darkness" image in [0, 1]: 0 is white paper, 1 is
full ink. Darkness is taken from the *minimum* colour channel so that
saturated sticks (green, blue, navy) count as fully dark, the same as black.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# A pixel darker than this is "ink" (axes, sticks, text).
INK = 0.5
# A horizontal ink run covering this fraction of the image width is an axis.
AXIS_MIN_WIDTH_FRACTION = 0.45
# Images tilted by less than this are left alone: rotating blurs thin sticks.
MIN_SKEW_DEGREES = 0.03
# Largest tilt searched for.
MAX_SKEW_DEGREES = 4.0


@dataclass(frozen=True)
class Panel:
    """One plotted spectrum: the pixel box that sticks and labels live in."""

    top: int  # first row of the panel's drawing area
    baseline_top: int  # first row of the x-axis line
    baseline_bottom: int  # last row of the x-axis line
    left: int  # first column right of the y-axis line
    right: int  # last usable column (inside the right frame line, if any)
    boxed: bool  # True when the plot has a full frame

    @property
    def baseline(self) -> float:
        """Row of y = 0, the centre of the x-axis line."""
        return (self.baseline_top + self.baseline_bottom) / 2


def load_darkness(path: str) -> np.ndarray:
    """Read an image, straighten it, and return its darkness map.

    The map is float32 with 0 = white paper and 1 = full ink.
    """
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read image: {path}")
    darkness = 1.0 - image.min(axis=2).astype(np.float32) / 255.0
    angle = estimate_skew_degrees(darkness)
    if abs(angle) > MIN_SKEW_DEGREES:
        darkness = _rotate(darkness, angle)
    return darkness


def estimate_skew_degrees(darkness: np.ndarray) -> float:
    """Return how far the plot is rotated, from the slope of its x-axis.

    Positive means the axis rises to the right on screen. Some images are
    scans tilted by a degree or so, which is enough to break every
    row-and-column assumption further down.

    The estimate is the shear angle at which the most ink lands in a single
    row: at the right angle the whole x-axis line collapses into one row.
    """
    rows, columns = np.nonzero(darkness > INK)
    if rows.size < 100:
        return 0.0
    if rows.size > 300_000:  # plenty for a line fit; keeps big scans fast
        keep = np.random.default_rng(0).choice(rows.size, 300_000, replace=False)
        rows, columns = rows[keep], columns[keep]
    height, width = darkness.shape
    centred = columns - width / 2

    def peak_row_count(angle_degrees: float) -> int:
        sheared = rows + centred * np.tan(np.radians(angle_degrees))
        return int(np.bincount(np.round(sheared).astype(int) + width).max())

    level = peak_row_count(0.0)
    coarse = np.arange(-MAX_SKEW_DEGREES, MAX_SKEW_DEGREES + 1e-9, 0.1)
    best = max(coarse, key=peak_row_count)
    fine = np.arange(best - 0.1, best + 0.1 + 1e-9, 0.01)
    best = max(fine, key=peak_row_count)
    # Only call it skewed when straightening clearly sharpens the axis.
    if peak_row_count(best) < 1.1 * level:
        return 0.0
    return float(best)


def _rotate(darkness: np.ndarray, skew_degrees: float) -> np.ndarray:
    """Rotate the image so a line skewed by `skew_degrees` becomes level."""
    height, width = darkness.shape
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), -skew_degrees, 1.0)
    return cv2.warpAffine(
        darkness, matrix, (width, height), flags=cv2.INTER_CUBIC, borderValue=0.0
    ).clip(0.0, 1.0)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [start, end) index pairs of the True runs in a 1-D mask."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return list(zip(edges[::2], edges[1::2]))


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    runs = _runs(mask)
    if not runs:
        return (0, 0)
    return max(runs, key=lambda r: r[1] - r[0])


def _horizontal_lines(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find long horizontal lines as (row_top, row_bottom, x_start, x_end)."""
    height, width = ink.shape
    min_length = AXIS_MIN_WIDTH_FRACTION * width
    candidate_rows = np.flatnonzero(ink.sum(axis=1) >= min_length)

    spans = {}
    for row in candidate_rows:
        start, end = _longest_run(ink[row])
        if end - start >= min_length:
            spans[int(row)] = (int(start), int(end))

    lines = []
    for row_start, row_end in _runs(np.isin(np.arange(height), list(spans))):
        rows = _axis_rows_only(spans, range(row_start, row_end))
        x_start = int(np.median([spans[r][0] for r in rows]))
        x_end = int(np.median([spans[r][1] for r in rows]))
        lines.append((min(rows), max(rows), x_start, x_end))
    return lines


# A row belongs to the same line as the widest row in its group only if its
# ink run is nearly as long.
_SAME_LINE_LENGTH_RATIO = 0.85


def _axis_rows_only(spans: dict[int, tuple[int, int]], rows) -> list[int]:
    """Drop rows that only touch the axis line, keeping the line itself.

    On a crowded spectrum the peaks near the baseline merge into a band
    several rows deep, and every row of that band carries enough ink to
    look like a line. Taken together with the axis they read as one thick
    line spanning only the crowded part of the plot, which costs the true
    axis its ends -- and with them the tick numbers and the calibration.

    The axis is the widest row in the group: it runs the full width of the
    plot, while the band stops where the peaks stop. Rows far short of it
    are peaks, not axis.
    """
    rows = list(rows)
    longest = max(spans[r][1] - spans[r][0] for r in rows)
    keep = [r for r in rows if spans[r][1] - spans[r][0] >= _SAME_LINE_LENGTH_RATIO * longest]
    return keep or rows


def _line_core(ink: np.ndarray, line: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """Drop the rows at the top of a line band that are not the line.

    In a crowded spectrum the sticks touch one another just above the x-axis
    and make rows of unbroken ink long enough to pass for part of it. They are
    shorter than the axis they stand on, so dropping the rows well short of
    the longest leaves the axis itself. Returns None if there is nothing to
    drop.

    Only the top is trimmed, because sticks stand above the axis and never
    below it, and the bottom row has to be kept exactly: the tick search
    probes immediately beneath it.
    """
    row_top, row_bottom, _, _ = line
    runs = [_longest_run(ink[row]) for row in range(row_top, row_bottom + 1)]
    lengths = [end - start for start, end in runs]
    threshold = 0.9 * max(lengths)
    first = row_top
    for row, length in zip(range(row_top, row_bottom + 1), lengths):
        if length >= threshold:
            break
        first = row + 1
    if first == row_top or first > row_bottom:
        return None
    # The ends are remeasured over the kept rows: taken over the whole band
    # they would be the sticks' extent, not the axis's.
    kept = runs[first - row_top :]
    x_start = int(np.median([start for start, _ in kept]))
    x_end = int(np.median([end for _, end in kept]))
    return (first, row_bottom, x_start, x_end)


def find_tick_columns(ink: np.ndarray, panel: Panel) -> list[float]:
    """Return the x positions (column centres) of tick marks under the axis."""
    thickness = panel.baseline_bottom - panel.baseline_top + 1
    probe_rows = slice(panel.baseline_bottom + 1, panel.baseline_bottom + 1 + max(3, thickness))
    below = ink[probe_rows, :].all(axis=0)
    below[: max(0, panel.left - 3 * thickness)] = False
    # A tick is short. A frame's side line also hangs below the frame's top
    # line, but keeps going, so an unbroken run this long is no tick.
    max_length = 12 * thickness + 12
    hanging = ink[panel.baseline_bottom + 1 : panel.baseline_bottom + 2 + max_length, :]
    run_length = np.cumprod(hanging, axis=0).sum(axis=0)
    ticks = []
    for start, end in _runs(below):
        if end - start > 4 * thickness + 2:  # a tick is thin, like the axis
            continue
        if run_length[start:end].max() > max_length:
            continue
        ticks.append((start + end - 1) / 2)
    return ticks


def _evenly_spaced(ticks: list[float], axis_length: int) -> bool:
    """True for a real row of axis ticks, which sit at a constant pitch.

    Rotated labels that touch a frame's top line also hang below it, but
    their strokes are irregular and packed far closer than ticks ever are.
    """
    if len(ticks) < 2:
        return False
    gaps = np.diff(ticks)
    return bool(gaps.min() > 0.03 * axis_length and gaps.max() <= 1.15 * gaps.min() + 2)


def find_panels(darkness: np.ndarray) -> list[Panel]:
    """Find every plotted panel in the image, top panel first."""
    ink = darkness > INK
    height, width = ink.shape
    lines = _horizontal_lines(ink)

    # An x-axis has tick marks hanging below it; the top line of a frame
    # does not. That is what separates the two.
    axes, frame_tops = [], []
    for line in lines:
        axis = _as_axis(ink, line) if line[1] + 4 < height else None
        if axis is not None:
            axes.append(axis)
        else:
            frame_tops.append(line)

    panels = []
    previous_bottom = 0
    for row_top, row_bottom, x_start, x_end in axes:
        tops_above = [f for f in frame_tops if previous_bottom <= f[0] < row_top]
        boxed = bool(tops_above)
        thickness = row_bottom - row_top + 1
        top = tops_above[-1][1] + 1 if boxed else previous_bottom
        left = _side_line_column(ink, row_top, x_start, thickness, side="left")
        right = _side_line_column(ink, row_top, x_end, thickness, side="right") if boxed else x_end - 1
        panels.append(Panel(top, row_top, row_bottom, left, right, boxed))
        previous_bottom = row_bottom + 1

    return panels


def _as_axis(
    ink: np.ndarray, line: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Return the line read as an x-axis, or None if it is not one.

    The band is tried as found and then with any touching sticks trimmed off
    its top. The right reading is the one whose ticks all sit within the
    line's own span: a tick hangs below the axis, so a tick beyond the end of
    the span means the span is the sticks' extent and not the axis's.
    """
    fallback = None
    for candidate in (line, _line_core(ink, line)):
        if candidate is None:
            continue
        top, bottom, left, right = candidate
        ticks = find_tick_columns(ink, Panel(0, top, bottom, left, right, False))
        if not _evenly_spaced(ticks, right - left):
            continue
        if all(left <= tick <= right for tick in ticks):
            return candidate
        fallback = fallback or candidate
    return fallback


def _side_line_column(
    ink: np.ndarray, baseline_top: int, x_end_of_axis: int, thickness: int, side: str
) -> int:
    """Return the first usable column inside a vertical axis or frame line.

    The x-axis run can overshoot the y-axis (the "0" tick pokes out), and a
    straightened scan leaves the line a few pixels wide, so the line is found
    as the tall unbroken ink near the end of the x-axis rather than assumed.
    """
    reach = 12 * thickness + 12
    if side == "left":
        low, high = x_end_of_axis, x_end_of_axis + reach
    else:
        low, high = x_end_of_axis - reach, x_end_of_axis + 1
    low, high = max(0, low), min(ink.shape[1], high)
    above = ink[max(0, baseline_top - 60 * thickness) : baseline_top, low:high]
    fallback = x_end_of_axis + thickness if side == "left" else x_end_of_axis - thickness - 1
    if above.size == 0:
        return fallback
    # Height of the unbroken ink run rising from the baseline in each column.
    rising = np.cumprod(above[::-1], axis=0).sum(axis=0)
    tall = np.flatnonzero(rising >= 0.9 * above.shape[0])
    if tall.size == 0:
        return fallback
    return low + int(tall.max()) + 2 if side == "left" else low + int(tall.min()) - 2
