"""Draw spectra as figures that imitate the challenge images.

Each figure is rendered from spectra whose peaks are known, and the renderer
records exactly what it put on the page: which peaks were drawn, which got a
label, and which header fields were printed. That record is the ground truth
the extractor is scored against.

The four plot styles and the hard cases follow docs/image_survey.md:

* ``relative`` - open axes, "Relative intensity (%)" / "Relative Abundance".
* ``intens``   - boxed, "Intens." and "x10^n" top-left, a header line top-right.
* ``counts``   - boxed, "x10^n" top-left, "Counts vs. Mass-to-Charge (m/z)".
* ``percent``  - boxed, "%" y label, "MS2 <precursor> ES+ CE<n>" header.

Hard cases: stacked panels lettered a-e, labels rotated by 90 degrees, crowded
labels pushed upward and joined to their stick by a grey leader line, JPEG
compression, slightly tilted "scans", and widths from about 640 to 6,100 px.
"""

from __future__ import annotations

import string
from dataclasses import asdict, dataclass, field
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from biohack.validate.mgf import MgfSpectrum

STYLES = ("relative", "intens", "counts", "percent")

# Preferred fonts first; the challenge images use Liberation and DejaVu faces.
_SANS = ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]
_SERIF = ["Liberation Serif", "Times New Roman", "DejaVu Serif"]
_STICK_COLOURS = {
    "relative": ["black", "black", "black", "navy"],
    "intens": ["black", "black", "red", "blue"],
    "counts": ["green", "green", "green", "black"],
    "percent": ["black", "black", "navy"],
}
_SAMPLE_NAMES = ["S3", "Peak 23", "Cpd. 21", "F24-4", "15a", "Fr. 7", "Cpd. 4"]
_Y_TOP = 118.0  # y-axis limit, in percent of the tallest peak
_MAX_STACKED_WIDTH = 3600


@dataclass
class PanelTruth:
    """What was drawn in one panel."""

    spectrum_id: str
    peaks: list[tuple[float, float]]  # (m/z, intensity as a fraction of the tallest)
    labelled: list[float] = field(default_factory=list)  # m/z of peaks given a label
    header: dict[str, str] = field(default_factory=dict)  # MGF fields printed
    # m/z of peaks that cannot be told apart on screen: under one pixel tall,
    # or drawn within one pixel of a taller peak.
    merged: list[float] = field(default_factory=list)


@dataclass
class FigureTruth:
    """What was drawn in one image file."""

    file_name: str
    style: str
    tags: list[str]
    panels: list[PanelTruth]

    def to_json(self) -> dict:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict) -> "FigureTruth":
        panels = [
            PanelTruth(
                p["spectrum_id"],
                [tuple(peak) for peak in p["peaks"]],
                list(p["labelled"]),
                dict(p["header"]),
                list(p.get("merged", [])),
            )
            for p in data["panels"]
        ]
        return cls(data["file_name"], data["style"], list(data["tags"]), panels)


def available_fonts() -> list[str]:
    """One sans and one serif family that this machine actually has."""
    found = []
    for families in (_SANS, _SERIF):
        for family in families:
            try:
                font_manager.findfont(family, fallback_to_default=False)
            except ValueError:
                continue
            found.append(family)
            break
    return found


def render_figure(
    figure_id: str,
    spectra: list[MgfSpectrum],
    style: str,
    rng: np.random.Generator,
    out_dir: Path,
    fonts: list[str],
) -> FigureTruth:
    """Render one image (one panel per spectrum) and return its ground truth."""
    n_panels = len(spectra)
    stacked = n_panels > 1
    max_width = _MAX_STACKED_WIDTH if stacked else 6100
    width_px = int(np.exp(rng.uniform(np.log(640), np.log(max_width))))
    width_in = rng.uniform(5.5, 10.0)
    dpi = width_px / width_in
    aspect = rng.uniform(2.0, 2.8) if stacked else rng.uniform(1.25, 2.6)
    height_in = width_in / aspect * n_panels
    stick_px = int(rng.choice([1, 1, 2, 3]))
    stick_colour = str(rng.choice(_STICK_COLOURS[style]))
    decimals = int(rng.choice([3, 4, 4, 5]))
    rotate_share = _rotated_label_share(style, rng)
    avoid_sticks = bool(rng.random() < 0.5)
    as_jpeg = bool(rng.random() < 0.2)
    # About 3.5% of the challenge images are tilted, by 0.3 to 1.0 degrees.
    tilt = float(rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)) if rng.random() < 0.04 else 0.0

    settings = {
        "font.family": str(rng.choice(fonts)),
        "font.size": float(rng.uniform(7.5, 10.0)),
        "axes.linewidth": float(rng.uniform(0.8, 1.3)),
        "mathtext.default": "regular",
    }
    truths: list[PanelTruth] = []
    used_rotation = used_leader = False
    with matplotlib.rc_context(settings):
        figure = Figure(figsize=(width_in, height_in), dpi=dpi, layout="constrained")
        canvas = FigureCanvasAgg(figure)
        axes = np.atleast_1d(figure.subplots(n_panels, 1, sharex=True))
        x_limits = _x_limits(spectra, rng)
        y_label = _y_label(style, rng)
        x_label_right = style in ("intens",) or (style == "relative" and rng.random() < 0.4)

        fixed_text: list[list] = []
        for index, (ax, spectrum) in enumerate(zip(axes, spectra)):
            spectrum_id = figure_id + (string.ascii_lowercase[index] if stacked else "")
            mz = np.array([p[0] for p in spectrum.peaks])
            intensity = np.array([p[1] for p in spectrum.peaks], dtype=float)
            percent = 100.0 * intensity / intensity.max()
            truth = PanelTruth(spectrum_id, [(float(m), float(p) / 100.0) for m, p in zip(mz, percent)])
            truths.append(truth)

            _style_axes(ax, style, x_limits, bottom=index == n_panels - 1)
            ax.vlines(mz, 0, percent, colors=stick_colour, linewidths=stick_px * 72.0 / dpi)
            fixed_text.append(_corner_text(ax, style, spectrum, truth, rng, stacked, index))
            if y_label and not stacked:
                ax.set_ylabel(y_label, rotation=0 if y_label == "%" else 90, labelpad=10)
        if y_label and stacked:
            figure.supylabel(y_label, fontsize=settings["font.size"])
        bottom = axes[-1]
        if style == "counts":
            bottom.set_xlabel("Counts vs. Mass-to-Charge (m/z)")
        else:
            bottom.set_xlabel("m/z", loc="right" if x_label_right else "center")

        # Lay the figure out once, then freeze it so label placement can work
        # in final pixel coordinates.
        canvas.draw()
        figure.set_layout_engine("none")
        renderer = canvas.get_renderer()
        for ax, spectrum, truth, fixed in zip(axes, spectra, truths, fixed_text):
            rotated, leader = _place_labels(
                ax, renderer, spectrum, truth, rng, decimals, rotate_share, avoid_sticks, fixed
            )
            used_rotation |= rotated
            used_leader |= leader
        canvas.draw()
        pixels = np.asarray(canvas.buffer_rgba())[..., :3].copy()

    image = Image.fromarray(pixels)
    if tilt:
        image = image.rotate(tilt, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))
    file_name = figure_id + (".jpg" if as_jpeg else ".png")
    if as_jpeg:
        image.save(out_dir / file_name, quality=int(rng.integers(60, 93)))
    else:
        image.save(out_dir / file_name)

    tags = []
    if stacked:
        tags.append("stacked panels")
    if used_rotation:
        tags.append("rotated labels")
    if used_leader:
        tags.append("leader lines")
    tags.append("JPEG" if as_jpeg else "PNG")
    if tilt:
        tags.append("tilted scan")
    tags.append("width < 1000 px" if width_px < 1000 else "width > 2500 px" if width_px > 2500 else "width 1000-2500 px")
    return FigureTruth(file_name, style, tags, truths)


def _rotated_label_share(style: str, rng: np.random.Generator) -> float:
    """Chance that any one label in this figure is rotated by 90 degrees."""
    if style == "counts":
        return 0.7 if rng.random() < 0.7 else 0.0
    return 0.3 if rng.random() < 0.15 else 0.0


def _x_limits(spectra: list[MgfSpectrum], rng: np.random.Generator) -> tuple[float, float]:
    """An axis range covering every panel's peaks, with uneven margins."""
    all_mz = [mz for spectrum in spectra for mz, _ in spectrum.peaks]
    low, high = min(all_mz), max(all_mz)
    span = max(high - low, 20.0)
    left = max(0.0, low - span * rng.uniform(0.03, 0.15))
    return left, high + span * rng.uniform(0.05, 0.3)


def _y_label(style: str, rng: np.random.Generator) -> str:
    if style == "relative":
        return str(rng.choice(["Relative intensity (%)", "Relative Abundance"]))
    return "%" if style == "percent" else ""


def _style_axes(ax, style: str, x_limits: tuple[float, float], bottom: bool) -> None:
    ax.set_xlim(*x_limits)
    ax.set_ylim(0, _Y_TOP)
    ax.tick_params(labelbottom=bottom)
    if style == "relative":
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks([0, 50, 100])
    elif style == "percent":
        ax.set_yticks([0, 100])
    else:
        ax.set_yticks([])


def _precursor(spectrum: MgfSpectrum) -> float | None:
    try:
        return float(spectrum.metadata.get("PEPMASS", "").split()[0])
    except (ValueError, IndexError):
        return None


def _collision_energy(spectrum: MgfSpectrum, rng: np.random.Generator) -> float:
    try:
        value = float(spectrum.metadata.get("COLLISION_ENERGY_1", "nan"))
    except ValueError:
        value = float("nan")
    if not np.isfinite(value) or not 1 <= value <= 200:
        value = float(rng.choice([10, 15, 20, 25, 30, 35, 40, 60]))
    return round(value, 1)


def _formula(spectrum: MgfSpectrum) -> str:
    """The library formula without its trailing charge sign."""
    return spectrum.metadata.get("FORMULA", "").rstrip("+-")


def _corner_text(
    ax, style: str, spectrum: MgfSpectrum, truth: PanelTruth, rng: np.random.Generator, stacked: bool, index: int
) -> list:
    """Draw the top-left text, the header line and the panel letter.

    Returns the text artists, which peak labels must then keep clear of, and
    records every MGF field the text prints in `truth.header`.
    """
    artists = []
    precursor = _precursor(spectrum)
    mode = spectrum.metadata.get("IONMODE", "").lower()
    sign = {"positive": "+", "negative": "-"}.get(mode)
    formula = _formula(spectrum)
    sample = str(rng.choice(_SAMPLE_NAMES))

    # Top-left: scale marks, then optionally a sample name and/or a formula.
    lines = []
    if style == "intens":
        lines += ["Intens.", f"x10$^{{{rng.integers(3, 8)}}}$"]
    elif style == "counts":
        lines += [f"x10$^{{{rng.integers(2, 7)}}}$", f"{rng.choice([1, 2, 4, 6, 8, 1.5, 2.5])}"]
    extra = rng.choice(["none", "sample", "formula", "both"], p=[0.4, 0.2, 0.3, 0.1])
    if extra in ("sample", "both"):
        lines.append(sample)
    if extra in ("formula", "both") and formula:
        lines.append(formula)
        truth.header["FORMULA"] = formula
    if lines:
        artists.append(
            ax.text(0.012, 0.975, "\n".join(lines), transform=ax.transAxes, ha="left", va="top", linespacing=1.25)
        )

    # Top-right: the acquisition header, in the wording that goes with the style.
    header = None
    if precursor is not None and sign is not None:
        energy = _collision_energy(spectrum, rng)
        if style == "intens" and rng.random() < 0.85:
            file_stem = f"{rng.choice(['AK', 'QT', 'LC', 'MS'])}_{rng.integers(20190101, 20231231)}_{rng.integers(100, 999)}"
            minutes = round(float(rng.uniform(0.5, 30.0)), 2)
            scan = int(rng.integers(50, 4000))
            with_energy = rng.random() < 0.7
            header = f"{file_stem}.d: {sign}MS2({precursor:.4f}), "
            header += f"{energy:.1f}eV, " if with_energy else ""
            header += f"{minutes:.2f}min #{scan}"
            truth.header.update(RTINSECONDS=f"{minutes * 60:.1f}", SCANS=str(scan))
            if with_energy:
                truth.header["COLLISION_ENERGY"] = f"{energy:.1f}"
        elif style == "counts" and rng.random() < 0.4:
            header = f"{sign}ESI Product Ion ({precursor:.4f}) CE {energy:g}"
            truth.header["COLLISION_ENERGY"] = f"{energy:g}"
        elif style == "percent" and rng.random() < 0.85:
            header = f"MS2 {precursor:.4f} ES{sign} CE{energy:.0f}"
            truth.header["COLLISION_ENERGY"] = f"{energy:.0f}"
    if header:
        truth.header.update(PEPMASS=f"{precursor:.4f}", IONMODE=mode)
        artists.append(ax.text(0.992, 0.975, header, transform=ax.transAxes, ha="right", va="top"))

    if stacked:
        letter = string.ascii_lowercase[index]
        size = 1.45 * matplotlib.rcParams["font.size"]
        artists.append(
            ax.text(0.012, 0.76 if len(lines) <= 2 else 0.58, letter, transform=ax.transAxes, ha="left", va="center", weight="bold", size=size)
        )
    return artists


def _place_labels(
    ax,
    renderer,
    spectrum: MgfSpectrum,
    truth: PanelTruth,
    rng: np.random.Generator,
    decimals: int,
    rotate_share: float,
    avoid_sticks: bool,
    fixed_text: list,
) -> tuple[bool, bool]:
    """Label the tallest peaks; return (any label rotated, any leader line).

    A label sits just above its stick. If that spot is taken - by another
    label, by corner text, or (in some figures) by a taller neighbouring
    stick - the label moves straight up until it fits and a thin grey leader
    line joins it to the stick, as in the challenge images. A label that
    cannot fit inside the axes is not drawn.
    """
    mz = np.array([p[0] for p in truth.peaks])
    percent = np.array([100.0 * p[1] for p in truth.peaks])
    n_labels = min(len(mz), int(rng.integers(2, 13)))
    order = np.argsort(-percent, kind="stable")[:n_labels]

    # An adduct is sometimes printed after the precursor peak's label.
    precursor = _precursor(spectrum)
    adduct = spectrum.metadata.get("ADDUCT", "")
    adduct_peak = None
    if precursor is not None and adduct and rng.random() < 0.3:
        near = [int(i) for i in order if abs(mz[i] - precursor) < 0.01]
        adduct_peak = near[0] if near else None

    to_pixels = ax.transData.transform
    to_data = ax.transData.inverted().transform
    box = ax.get_window_extent(renderer)
    occupied = [artist.get_window_extent(renderer) for artist in fixed_text]
    occupied = [(b.x0, b.y0, b.x1, b.y1) for b in occupied]
    stick_tops = to_pixels(np.column_stack([mz, percent]))
    truth.merged = _merged_peaks(mz, percent, stick_tops, to_pixels((0.0, 0.0))[1])
    line_height = ax.text(0, 0, "0123456789", alpha=0).get_window_extent(renderer).height
    gap = 0.35 * line_height
    any_rotated = any_leader = False

    for i in order:
        text = f"{mz[i]:.{decimals}f}"
        if i == adduct_peak:
            text += f" {adduct}"
        rotated = bool(rng.random() < rotate_share)
        label = ax.text(mz[i], percent[i], text, ha="center", va="bottom", rotation=90 if rotated else 0,
                        size=0.9 * matplotlib.rcParams["font.size"])
        label.set_in_layout(False)
        extent = label.get_window_extent(renderer)
        width, height = extent.width, extent.height
        x, top = stick_tops[i]
        low = top + gap
        placed = None
        while low + height <= box.y1 - 2:
            candidate = (x - width / 2, low, x + width / 2, low + height)
            blocked = any(_overlap(candidate, other, pad=1.5) for other in occupied)
            if not blocked and avoid_sticks:
                others = np.arange(len(mz)) != i
                blocked = bool(
                    np.any(others & (np.abs(stick_tops[:, 0] - x) < width / 2 + 2) & (stick_tops[:, 1] > low))
                )
            if not blocked:
                placed = candidate
                break
            low += 0.6 * line_height
        if placed is None or placed[0] < box.x0 + 2 or placed[2] > box.x1 - 2:
            label.remove()
            continue

        label.set_position(to_data((x, low)))
        occupied.append(placed)
        truth.labelled.append(float(mz[i]))
        any_rotated |= rotated
        if low > top + gap + 1:
            any_leader = True
            leader_top = to_data((x, low - 0.15 * gap))[1]
            ax.plot([mz[i], mz[i]], [percent[i], leader_top], color="0.6", linewidth=0.5, solid_capstyle="butt")
        if i == adduct_peak:
            truth.header["ADDUCT"] = adduct
            truth.header.setdefault("PEPMASS", f"{mz[i]:.{decimals}f}")
    return any_rotated, any_leader


def _merged_peaks(mz: np.ndarray, percent: np.ndarray, stick_tops: np.ndarray, baseline: float) -> list[float]:
    """Peaks with no stick of their own on screen (see `PanelTruth.merged`)."""
    merged = []
    for i in range(len(mz)):
        close = np.abs(stick_tops[:, 0] - stick_tops[i, 0]) < 1.0
        taller = (percent > percent[i]) | ((percent == percent[i]) & (np.arange(len(mz)) < i))
        if stick_tops[i, 1] - baseline < 1.0 or np.any(close & taller):
            merged.append(float(mz[i]))
    return merged


def _overlap(a: tuple, b: tuple, pad: float) -> bool:
    return a[0] < b[2] + pad and b[0] < a[2] + pad and a[1] < b[3] + pad and b[1] < a[3] + pad
