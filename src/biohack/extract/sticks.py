"""Find the peak sticks in a panel and measure their position and height.

A stick is a thin vertical line rising from the x-axis. Three things make
this harder than scanning columns:

* **Leader lines.** A crowded label is joined to its stick by a thin grey
  line that continues upward from the stick's top. It is lighter than a
  stick, and must not be counted as stick height.
* **Touching sticks.** Peaks closer than a few pixels fuse into one blob.
  Looking at the blob row by row from the axis upward, the amount of ink per
  row drops each time one of the fused sticks ends; each drop is a peak.
* **Anti-aliasing.** Edges are blurred, which is used here: ink-weighted
  centroids give sub-pixel positions and heights.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter

from biohack.extract.geometry import INK, Panel, _runs

# Ink this faint next to the axis is ignored when looking for stick columns.
COLUMN_INK = 0.25
# A drop in a blob's per-row ink of this fraction of one stick ends a peak.
DROP_FRACTION = 0.4
# Below this fraction of one stick's ink, what remains is a leader line.
STICK_FLOOR_FRACTION = 0.65
# A leader line's darkest pixel is lighter than this fraction of a stick's.
LEADER_CORE_FRACTION = 0.7
# Darkest the axis's smear into the row above it is taken to be. The smear
# is anti-aliasing, so it is always faint; a row darker than this across
# most of its width is a crowd of peaks, not smear, and subtracting it
# would erase the very sticks being looked for.
MAX_SMEAR = 0.3


@dataclass(frozen=True)
class Stick:
    """One drawn peak, in pixel units."""

    x: float  # sub-pixel column of the stick's centre
    height: float  # pixels above y = 0
    x_low: float  # leftmost column of the blob the stick belongs to
    x_high: float  # rightmost column of that blob
    top_row: float  # image row of the stick's top


def _ink_above_axis(darkness: np.ndarray, panel: Panel) -> np.ndarray:
    """Return the panel's ink re-indexed so row 0 sits just above the x-axis.

    The axis is followed column by column instead of assumed level: a
    straightened scan can still drift by a pixel or two across its width,
    which would otherwise read as a row of tiny sticks. Any ink the axis
    smears into the rows above it is removed as a per-row background.
    """
    columns = np.arange(panel.left, panel.right + 1)
    thickness = panel.baseline_bottom - panel.baseline_top + 1
    margin = thickness + 4
    band_top = max(0, panel.baseline_top - margin)
    band = darkness[band_top : panel.baseline_bottom + margin + 1, panel.left : panel.right + 1] > INK
    # The axis is the *last* unbroken ink in each column of the band; its
    # top is found by walking up from its bottom edge.
    from_bottom = band[::-1]
    bottom_edge = np.argmax(from_bottom, axis=0)
    solid = np.take_along_axis(
        np.cumsum(~from_bottom, axis=0), bottom_edge[None, :], axis=0
    )
    run = (np.cumsum(~from_bottom, axis=0) == solid) & (np.arange(band.shape[0])[:, None] >= bottom_edge)
    run_length = np.minimum(run.sum(axis=0), thickness + 1)  # a stick is not axis
    local_top = band_top + band.shape[0] - bottom_edge - run_length
    window = max(51, (len(columns) // 25) | 1)
    local_top = np.round(median_filter(local_top.astype(float), size=window, mode="nearest")).astype(int)

    n_rows = int(local_top.min() - panel.top)
    if n_rows <= 0:
        return np.zeros((0, len(columns)), dtype=np.float32)
    source_rows = local_top[None, :] - 1 - np.arange(n_rows)[:, None]
    area = darkness[np.clip(source_rows, 0, None), columns[None, :]]
    background = np.minimum(np.median(area, axis=1, keepdims=True), MAX_SMEAR)
    return np.clip(area - background, 0.0, 1.0)


def _rise(column_ink: np.ndarray) -> np.ndarray:
    """Per column, the height of the unbroken ink run standing on the axis."""
    return np.cumprod(column_ink, axis=0).sum(axis=0)


def find_sticks(darkness: np.ndarray, panel: Panel) -> list[Stick]:
    """Return every stick drawn in the panel, left to right."""
    ink = _ink_above_axis(darkness, panel)
    if ink.size == 0:
        return []
    rise = _rise(ink > COLUMN_INK)

    # Blobs: runs of neighbouring columns with ink standing on the axis.
    blobs = []
    for start, end in _runs(rise >= 1):
        if start <= 1 or end >= ink.shape[1] - 1:
            continue  # the end of an axis or a frame line, not a stick
        low, high = max(0, start - 1), min(ink.shape[1], end + 1)
        blob_height = int(rise[start:end].max())
        block = ink[:blob_height, low:high]
        blobs.append((low, high, block * _reach_mask(rise[low:high], blob_height)))
    if not blobs:
        return []

    # One stick's worth of ink per row, and how dark a stick's core is.
    # Measured halfway up each blob: by then any shorter sticks fused into
    # it have usually ended, leaving a single stick.
    middles = [block[block.shape[0] // 2] for _, _, block in blobs]
    unit = float(np.median([row.sum() for row in middles]))
    core = float(np.median([row.max() for row in middles]))

    axis_half_thickness = (panel.baseline_bottom - panel.baseline_top + 1) / 2
    sticks = []
    for low, high, block in blobs:
        for x_offset, height in _peaks_in_blob(block, unit, core):
            sticks.append(
                Stick(
                    x=panel.left + low + x_offset,
                    height=height + axis_half_thickness,
                    x_low=panel.left + low,
                    x_high=panel.left + high - 1,
                    top_row=panel.baseline_top - height,
                )
            )
    return sorted(sticks, key=lambda stick: stick.x)


def _reach_mask(heights: np.ndarray, n_rows: int) -> np.ndarray:
    """Mask keeping each column's ink only as high as its stick reaches.

    Ink above a column's own run is something else (a label, usually). The
    faint anti-aliased columns at a stick's sides are too light to register a
    run of their own, so each column may reach as high as its neighbours.
    """
    padded = np.concatenate([[0], heights, [0]])
    reach = np.maximum(padded[:-2], np.maximum(padded[1:-1], padded[2:]))
    return np.arange(n_rows)[:, None] < reach[None, :]


def _peaks_in_blob(block: np.ndarray, unit: float, core: float) -> list[tuple[float, float]]:
    """Split a blob into peaks; return (x offset, height) for each.

    `block[i]` is the blob's ink on the i-th row above the axis. Walking up,
    each sustained drop in the row total marks the top of one stick.
    """
    # Blank rows on top, so a stick that fills the block still has an end.
    block = np.vstack([block, np.zeros((4, block.shape[1]), dtype=block.dtype)])
    # Sticks only ever end on the way up, so the true row total never
    # rises. Taking the running minimum removes bumps where label text
    # touches the blob; the median first stops one noisy row from sticking.
    totals = np.minimum.accumulate(median_filter(block.sum(axis=1), size=3, mode="nearest"))
    n_rows = totals.size
    floor = STICK_FLOOR_FRACTION * unit
    # The row touching the axis is often blurred into it, so judge by the
    # strongest of the first few rows.
    if n_rows == 0 or block[:3].sum(axis=1).max() < floor:
        return []

    peaks = []
    level_start = 0
    row = 0
    while row < n_rows:
        level = float(np.median(totals[level_start : row + 1]))
        ahead = totals[row + 1 : row + 3]
        next_level = float(ahead.max()) if ahead.size else 0.0
        if level - next_level < DROP_FRACTION * unit:
            row += 1
            continue

        # A stick ends here. `row` becomes its last fully inked row, and
        # `settle` the first row of whatever continues above it.
        while row > level_start and totals[row] < level - 0.15 * unit:
            row -= 1
        settle = row + 1
        while settle + 1 < n_rows and totals[settle] - totals[settle + 1] > 0.15 * unit:
            settle += 1
        above = totals[settle : settle + 4]
        level_above = float(np.median(above)) if above.size else 0.0

        below_rows = block[max(level_start, row - 5) : row + 1]
        above_rows = block[settle : settle + 4]
        ended = below_rows.mean(axis=0)
        if above_rows.size and level_above >= floor:  # another stick carries on
            ended = ended - above_rows.mean(axis=0)
        ended = np.clip(ended, 0.0, None)

        # What ended is a stick unless it is as pale as a leader line.
        # (A stick drawn between pixel columns is pale too, but spread over
        # two columns, so it still carries a stick's worth of ink.)
        pale = ended.max() < LEADER_CORE_FRACTION * core and ended.sum() < floor
        if ended.sum() > 0 and not pale:
            # Sub-pixel height: full rows plus the partly inked rows on top.
            partial = np.clip((totals[row + 1 : settle] - level_above) / (level - level_above), 0, 1)
            height = row + 1 + float(partial.sum())
            # A drop worth several sticks is several sticks ending together.
            n_ended = max(1, round((level - level_above) / unit))
            peaks.extend((x_offset, height) for x_offset in _split_centroids(ended, n_ended))

        if level_above < floor:
            break
        level_start = settle
        row = settle
    return peaks


def _split_centroids(profile: np.ndarray, parts: int) -> list[float]:
    """Cut an ink profile into `parts` equal shares and return each centroid."""
    positions = np.arange(profile.size)
    if parts == 1:
        return [float((profile * positions).sum() / profile.sum())]
    cumulative = np.cumsum(profile) / profile.sum()
    centroids = []
    for part in range(parts):
        low, high = part / parts, (part + 1) / parts
        # Share of each column's ink that falls inside this slice.
        previous = np.concatenate([[0.0], cumulative[:-1]])
        share = np.clip(np.minimum(cumulative, high) - np.maximum(previous, low), 0.0, None)
        centroids.append(float((share * positions).sum() / share.sum()))
    return centroids
