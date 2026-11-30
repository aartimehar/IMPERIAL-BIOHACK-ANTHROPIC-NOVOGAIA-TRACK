"""Image in, spectra out: the whole extractor for one image file."""

from __future__ import annotations

import string
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from biohack.extract import text as ocr
from biohack.extract.calibrate import Calibration, fit_from_ticks, refine_from_labels
from biohack.extract.geometry import INK, Panel, find_panels, find_tick_columns, load_darkness
from biohack.extract.header import parse_header
from biohack.extract.labels import looks_numeric, parse_label, split_adduct
from biohack.extract.sticks import Stick, find_sticks

# A labelled peak too small to see is still a peak; give it this height (px).
UNSEEN_PEAK_HEIGHT = 0.5


@dataclass
class Spectrum:
    """One extracted spectrum, ready to be written as an MGF block."""

    spectrum_id: str
    peaks: list[tuple[float, float]] = field(default_factory=list)  # (m/z, 0-1)
    metadata: dict[str, str] = field(default_factory=dict)
    other_text: list[str] = field(default_factory=list)  # text that was not a label


@dataclass
class _Label:
    value: float
    centre_x: float
    adduct: str | None


def extract_image(path: str | Path, trace: dict | None = None) -> list[Spectrum]:
    """Extract every spectrum drawn in one image, top panel first.

    Pass a dict as `trace` to have the intermediate results (panels, ticks,
    sticks, labels, calibration) recorded into it, e.g. for the web viewer.
    """
    path = Path(path)
    darkness = load_darkness(str(path))
    panels = find_panels(darkness)
    if trace is not None:
        trace["image_size"] = [int(darkness.shape[1]), int(darkness.shape[0])]
        trace["panels"] = panels
    if not panels:
        return [Spectrum(path.stem)]

    text_height = ocr.estimate_text_height(darkness, panels[-1])
    clean = ocr.erase_vertical_lines(darkness, int(1.8 * text_height))
    clean = ocr.erase_horizontal_lines(clean, 4 * text_height)

    # Stacked panels share one x-axis; only the bottom one has tick numbers.
    rough = _calibrate_from_ticks(darkness, clean, panels[-1], text_height, trace)
    if trace is not None:
        trace["text_height"] = text_height
        trace["rough_calibration"] = rough
        trace["calibration_source"] = "ticks" if rough is not None else None

    readings = []
    for panel in panels:
        sticks = find_sticks(darkness, panel)
        labels, other_text = _read_panel_text(clean, panel, sticks, rough, text_height)
        readings.append((sticks, labels, other_text))
    if trace is not None:
        trace["readings"] = readings
    if rough is None:
        rough = _calibrate_from_label_positions(readings)
        if trace is not None and rough is not None:
            trace["rough_calibration"] = rough
            trace["calibration_source"] = "label positions"
    if rough is None:
        return [Spectrum(_spectrum_id(path.stem, i, len(panels))) for i in range(len(panels))]

    calibration = _refine(rough, readings)
    if trace is not None:
        trace["calibration"] = calibration

    spectra = []
    for index, (sticks, labels, other_text) in enumerate(readings):
        spectrum = Spectrum(_spectrum_id(path.stem, index, len(panels)), other_text=other_text)
        spectrum.peaks = _build_peaks(sticks, labels, calibration)
        heaviest = max((mz for mz, _ in spectrum.peaks), default=None)
        spectrum.metadata = parse_header(other_text, max_peak_mz=heaviest)
        adducts = [label for label in labels if label.adduct]
        if adducts:  # an adduct is printed next to the precursor peak
            spectrum.metadata["ADDUCT"] = adducts[0].adduct
            spectrum.metadata.setdefault("PEPMASS", f"{adducts[0].value}")
        spectra.append(spectrum)
    return spectra


def _spectrum_id(stem: str, index: int, n_panels: int) -> str:
    """`0578` for a single plot; `0578a`, `0578b`, ... for stacked panels."""
    return stem if n_panels == 1 else f"{stem}{string.ascii_lowercase[index]}"


def _calibrate_from_ticks(
    darkness: np.ndarray,
    clean: np.ndarray,
    panel: Panel,
    text_height: int,
    trace: dict | None = None,
) -> Calibration | None:
    """Read the tick numbers under the axis and fit pixel column to m/z."""
    ink = darkness > INK
    ticks = find_tick_columns(ink, panel)
    if trace is not None:
        trace["ticks"] = ticks
        trace["tick_readings"] = []
    if len(ticks) < 2:
        return None
    pitch = float(np.median(np.diff(ticks)))

    below = ink[panel.baseline_bottom + 1 :, int(round(ticks[0]))]
    tick_length = int(np.argmin(below)) if not below.all() else 0
    top = panel.baseline_bottom + 1 + tick_length + 1
    region = (
        max(0, int(ticks[0] - pitch / 2)),
        top,
        min(darkness.shape[1], int(ticks[-1] + pitch / 2)),
        min(darkness.shape[0], top + int(2.2 * text_height)),
    )
    columns, values = [], []
    for box in ocr.find_text_boxes(clean, region, text_height, allow_rotated=False):
        reading = ocr.read_box(clean, box, numeric=True)
        try:
            value = float(reading)
        except ValueError:
            continue
        nearest = min(ticks, key=lambda tick: abs(tick - box.centre_x))
        if abs(nearest - box.centre_x) <= 0.4 * pitch:
            columns.append(nearest)
            values.append(value)
            if trace is not None:
                trace["tick_readings"].append((nearest, value))
    return fit_from_ticks(columns, values)


def _read_panel_text(
    clean: np.ndarray,
    panel: Panel,
    sticks: list[Stick],
    rough: Calibration | None,
    text_height: int,
) -> tuple[list[_Label], list[str]]:
    """OCR a panel and sort its text into peak labels and everything else."""
    area = clean.copy()
    # Short sticks survive the line eraser and would be read as "1" or "|".
    for stick in sticks:
        if stick.height < 2.0 * text_height:
            top = int(np.floor(stick.top_row)) - 1
            area[top : panel.baseline_top, int(stick.x_low) - 1 : int(stick.x_high) + 2] = 0.0

    region = (panel.left, panel.top, panel.right + 1, panel.baseline_top)
    boxes = ocr.find_text_boxes(area, region, text_height)
    boxes.sort(key=lambda box: (round(box.centre_y / text_height), box.left))

    labels, other_text = [], []
    for box in boxes:
        reading = ocr.read_box(area, box)
        number_text, adduct = split_adduct(reading)
        tokens = number_text.split()
        # Two labels side by side can be segmented as one snippet.
        if not (len(tokens) > 1 and all(looks_numeric(token) for token in tokens)):
            tokens = [number_text]
        found = []
        for position, token in enumerate(tokens):
            centre_x = box.left + box.width * (position + 0.5) / len(tokens)
            width = box.width / len(tokens)
            value = _label_value(area, box, token, centre_x, width, rough, text_height, len(tokens) == 1)
            if value is not None:
                found.append(_Label(value, centre_x, adduct))
        if found:
            labels.extend(found)
        elif reading:
            other_text.append(reading)
    return labels, other_text


def _label_value(
    area: np.ndarray,
    box: ocr.TextBox,
    token: str,
    centre_x: float,
    width: float,
    rough: Calibration | None,
    text_height: int,
    may_reread: bool,
) -> float | None:
    """Parse one label token, rereading it digits-only if the first try fails."""
    if rough is None:
        # No axis scale yet: accept only a cleanly printed number.
        try:
            return float(token) if "." in token and looks_numeric(token) else None
        except ValueError:
            return None
    expected = rough.mz(centre_x)
    tolerance = abs(rough.slope) * (0.6 * width + 2 * text_height)
    value = parse_label(token, expected, tolerance)
    if value is None and may_reread and looks_numeric(token):
        value = parse_label(ocr.read_box(area, box, numeric=True), expected, tolerance)
    return value


def _calibrate_from_label_positions(readings: list) -> Calibration | None:
    """Last resort when tick numbers cannot be read: labels sit over peaks."""
    columns = [label.centre_x for _, labels, _ in readings for label in labels]
    values = [label.value for _, labels, _ in readings for label in labels]
    return fit_from_ticks(columns, values)


def _nearest_stick(sticks: list[Stick], column: float) -> Stick | None:
    """The stick a label at `column` belongs to, if one is close enough.

    When several sticks are about equally near, the label belongs to the
    tallest: labels mark the prominent peak of a cluster, not its shoulder.
    """
    in_reach = [
        (abs(stick.x - column), stick)
        for stick in sticks
        if abs(stick.x - column) <= 3.0 + (stick.x_high - stick.x_low) / 2
    ]
    if not in_reach:
        return None
    nearest = min(distance for distance, _ in in_reach)
    return max((s for d, s in in_reach if d <= nearest + 1.5), key=lambda s: s.height)


def _refine(rough: Calibration, readings: list) -> Calibration:
    """Sharpen the calibration using labels that sit on exactly one stick."""
    calibration = rough
    for _ in range(2):
        columns, values = [], []
        for sticks, labels, _ in readings:
            owners: dict[int, list[_Label]] = {}
            for label in labels:
                stick = _nearest_stick(sticks, calibration.column(label.value))
                if stick is not None:
                    owners.setdefault(id(stick), []).append(label)
            by_id = {id(stick): stick for stick in sticks}
            for stick_id, owned in owners.items():
                if len(owned) == 1:
                    columns.append(by_id[stick_id].x)
                    values.append(owned[0].value)
        calibration = refine_from_labels(rough, columns, values)
    return calibration


def _build_peaks(
    sticks: list[Stick], labels: list[_Label], calibration: Calibration
) -> list[tuple[float, float]]:
    """Combine sticks and labels into (m/z, relative intensity) peaks.

    A labelled stick takes its m/z from the label, which is far more precise
    than a pixel position. An unlabelled stick takes it from the calibration.
    A label with no visible stick is a peak too small to draw.
    """
    labelled: dict[int, list[float]] = {}
    unseen = []
    for label in labels:
        stick = _nearest_stick(sticks, calibration.column(label.value))
        if stick is None:
            unseen.append(label.value)
        else:
            labelled.setdefault(id(stick), []).append(label.value)

    raw = []
    for stick in sticks:
        values = labelled.get(id(stick)) or [round(calibration.mz(stick.x), 4)]
        raw.extend((value, stick.height) for value in values)
    raw.extend((value, UNSEEN_PEAK_HEIGHT) for value in unseen)
    if not raw:
        return []
    tallest = max(height for _, height in raw)
    return sorted((mz, height / tallest) for mz, height in raw)
