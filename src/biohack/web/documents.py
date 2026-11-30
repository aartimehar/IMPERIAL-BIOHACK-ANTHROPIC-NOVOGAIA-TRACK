"""Find the spectrum figures in a PDF and cut each one out as an image.

Papers, supplier certificates and contract-lab reports carry spectra as
figures. Each page is rendered, every x-axis with evenly spaced tick marks
under it is found, and the plot around it is cropped with room for its
tick numbers and labels. Stacked panels that share an x-range become one
figure, as the extractor expects. A crop is kept only if the extractor's
own panel finder accepts it, so what comes out can be read like any other
uploaded figure.

The page-level axis search differs from the extractor's in one way: an axis
need only span a small share of the page, since a figure in one column of a
two-column paper is well under half the page wide.

PDF rendering uses pdfium (pypdfium2, Apache-2.0 / BSD-3-Clause).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from biohack.extract.geometry import INK, _as_axis, _axis_rows_only, _runs, find_panels

RENDER_DPI = 200
MAX_PAGES = 30
MAX_PAGE_PIXELS = 4000 * 4000
# An axis on a page must be at least this share of the page's width...
MIN_AXIS_SHARE = 0.15
# ...and at least this many pixels at RENDER_DPI (about 0.8 inch).
MIN_AXIS_PX = 160


@dataclass(frozen=True)
class Figure:
    page: int  # 1-based
    index: int  # 1-based, top to bottom, left to right within the page
    box: tuple[int, int, int, int]  # left, top, right, bottom in page pixels
    image: object  # PIL.Image.Image (RGB)
    panels: int


def is_pdf(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def figures_from_pdf(data: bytes, max_pages: int = MAX_PAGES) -> tuple[list[Figure], int]:
    """Every spectrum figure in the PDF, and the number of pages read."""
    import pypdfium2 as pdfium

    try:
        document = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as error:
        raise ValueError(f"not a readable PDF ({error})") from error
    figures: list[Figure] = []
    try:
        pages = min(len(document), max_pages)
        for number in range(pages):
            page = document[number]
            try:
                width, height = page.get_size()
                scale = RENDER_DPI / 72
                if width * height * scale * scale > MAX_PAGE_PIXELS:
                    scale = (MAX_PAGE_PIXELS / (width * height)) ** 0.5
                image = page.render(scale=scale).to_pil().convert("RGB")
            finally:
                page.close()
            figures.extend(figures_on_page(image, number + 1))
    finally:
        document.close()
    return figures, pages


def figures_on_page(image, page: int = 1) -> list[Figure]:
    """Spectrum figures on one rendered page (a PIL RGB image)."""
    rgb = np.asarray(image)
    darkness = 1.0 - rgb.min(axis=2).astype(np.float32) / 255.0
    ink = darkness > INK
    out = []
    for box in figure_boxes(ink):
        left, top, right, bottom = box
        crop = darkness[top:bottom, left:right]
        panels = find_panels(crop)
        if not panels:
            continue
        out.append(Figure(page, len(out) + 1, box, image.crop(box), len(panels)))
    return out


def figure_boxes(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Crop boxes (left, top, right, bottom) around each figure's axes."""
    height, width = ink.shape
    plots = []
    for line in _page_lines(ink, max(MIN_AXIS_PX, MIN_AXIS_SHARE * width)):
        # Check the line on its own columns: the tick search scans whole rows,
        # and a figure beside this one has ticks on the same rows.
        top_row, bottom_row, x_start, x_end = line
        margin = max(20, (x_end - x_start) // 20)
        lo, hi = max(0, x_start - margin), min(width, x_end + margin)
        axis = _as_axis(ink[:, lo:hi], (top_row, bottom_row, x_start - lo, x_end - lo))
        if axis is None:
            continue
        top_row, bottom_row, left, right = axis[0], axis[1], axis[2] + lo, axis[3] + lo
        plots.append([_plot_top(ink, top_row, left, right), top_row, bottom_row, left, right])

    # Stacked panels: same x-range, each plot starting just below the last axis.
    groups: list[list[list[int]]] = []
    for plot in sorted(plots, key=lambda p: p[1]):
        span = plot[4] - plot[3]
        for group in groups:
            last = group[-1]
            same_x = abs(last[3] - plot[3]) <= 0.03 * span and abs(last[4] - plot[4]) <= 0.03 * span
            if same_x and 0 <= plot[0] - last[2] <= 0.3 * span:
                group.append(plot)
                break
        else:
            groups.append([plot])

    boxes = []
    for group in groups:
        left = min(p[3] for p in group)
        right = max(p[4] for p in group)
        span = right - left
        top = min(p[0] for p in group)
        bottom = max(p[2] for p in group)
        pad_top = int(min(max(0.10 * span, 30), 0.25 * (bottom - top) + 30))
        pad_bottom = int(min(max(0.16 * span, 70), 260))
        boxes.append(
            (
                max(0, int(left - max(0.13 * span, 60))),
                max(0, top - pad_top),
                min(width, int(right + max(0.05 * span, 20))),
                min(height, bottom + pad_bottom),
            )
        )
    return _trim_overlaps(boxes)


def _page_lines(ink: np.ndarray, min_length: float) -> list[tuple[int, int, int, int]]:
    """Horizontal lines at least `min_length` long: (row_top, row_bottom, x_start, x_end).

    Like the extractor's line finder, but several lines may share a row (two
    figures side by side), so each row's runs are taken separately.
    """
    height, _ = ink.shape
    rows = np.flatnonzero(ink.sum(axis=1) >= min_length)
    segments: list[tuple[int, int, int]] = []
    for row in rows:
        for start, end in _runs(ink[row]):
            if end - start >= min_length:
                segments.append((int(row), int(start), int(end)))

    # Join segments on consecutive rows that overlap in x into one line.
    lines: list[dict] = []
    open_lines: list[dict] = []
    for row, start, end in segments:
        match = None
        for line in open_lines:
            if line["last"] >= row - 1 and min(line["end"], end) - max(line["start"], start) > 0.5 * (end - start):
                match = line
                break
        if match is None:
            match = {"rows": {}, "start": start, "end": end, "last": row}
            lines.append(match)
        match["rows"][row] = (start, end)
        match["last"] = row
        open_lines = [line for line in lines if line["last"] >= row - 1]

    out = []
    for line in lines:
        spans = line["rows"]
        keep = _axis_rows_only(spans, sorted(spans))
        x_start = int(np.median([spans[r][0] for r in keep]))
        x_end = int(np.median([spans[r][1] for r in keep]))
        out.append((min(keep), max(keep), x_start, x_end))
    return out


def _plot_top(ink: np.ndarray, axis_top: int, left: int, right: int) -> int:
    """Top row of the plot standing on this axis: where its y-axis line ends."""
    span = right - left
    columns = slice(max(0, left - 4), min(ink.shape[1], left + 12))
    above = ink[: axis_top, columns][::-1]
    if above.size:
        rising = np.cumprod(above, axis=0).sum(axis=0)
        tallest = int(rising.max())
        if tallest >= 0.12 * span:
            return axis_top - tallest
    # No y-axis line: assume the plot is a little wider than tall.
    return max(0, axis_top - int(0.6 * span))


def _trim_overlaps(boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
    """Drop boxes inside another; order the rest top to bottom, left to right."""
    def inside(a, b):
        return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]

    kept = [b for i, b in enumerate(boxes) if not any(i != j and inside(b, o) and b != o for j, o in enumerate(boxes))]
    unique = list(dict.fromkeys(kept))
    return sorted(unique, key=lambda b: (b[1] // 50, b[0]))
