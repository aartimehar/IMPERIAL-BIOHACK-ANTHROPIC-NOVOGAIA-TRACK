"""PeakLift's API: figure in, spectra out. Nothing is stored.

Every call takes what it needs in the request and returns the whole answer,
so the server keeps no files, no sessions and no state between requests.
The browser holds the user's workspace. That keeps uploads private, lets the
API scale to any number of copies, and lets the website live on a different
host (Vercel) from the API (any container host with Tesseract).

    read_figure(png_or_jpeg_bytes, name) -> the extraction, its quality, and every
                                            intermediate result the page draws
    split_pdf(pdf_bytes, name)           -> each spectrum figure in the PDF, as PNG
    formula(spectrum)                    -> molecular formulas that fit the masses

Only the standard library is imported at module level; the pipeline's heavy
dependencies load on first use.
"""

from __future__ import annotations

import base64
import io
import tempfile
import threading
import time
from dataclasses import asdict
from pathlib import Path

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000  # a 6,300 x 6,300 figure; larger is refused before decoding
# First bytes of the formats accepted, so a renamed file is refused rather
# than handed to the decoder.
IMAGE_MAGIC = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg"}

# OCR is the expensive part; at most this many figures are read at once, so
# a burst of requests queues instead of exhausting the machine.
_slots = threading.BoundedSemaphore(2)


def clean_stem(filename: str) -> str:
    """A safe file stem from whatever name the browser sent."""
    stem = "".join(c for c in Path(filename or "").stem if c.isalnum() or c in "-_")[:48]
    return stem.lstrip("-_") or "figure"


def image_suffix(data: bytes) -> str:
    suffix = next((s for magic, s in IMAGE_MAGIC.items() if data.startswith(magic)), None)
    if suffix is None:
        raise ValueError("not a PNG or JPEG image")
    return suffix


def _check_size(data: bytes) -> None:
    if not data:
        raise ValueError("the file is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"the file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")


# ---------------------------------------------------------------- figures


def read_figure(data: bytes, filename: str) -> dict:
    """Read one spectrum figure. Returns everything the page shows for it."""
    from PIL import Image

    _check_size(data)
    suffix = image_suffix(data)
    with Image.open(io.BytesIO(data)) as probe:
        width, height = probe.size
    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("the image is too large; scale it below 40 megapixels")

    stem = clean_stem(filename)
    started = time.perf_counter()
    # The extractor reads from a path and names spectra after the file stem.
    with tempfile.TemporaryDirectory(prefix="peaklift-") as folder:
        path = Path(folder) / f"{stem}{suffix}"
        path.write_bytes(data)
        with _slots:
            result = _extract(path)
    result["name"] = f"{stem}{suffix}"
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


def _extract(path: Path) -> dict:
    from biohack.extract.geometry import load_darkness
    from biohack.extract.mgf import format_spectrum
    from biohack.extract.pipeline import _nearest_stick, extract_image
    from biohack.web import quality

    trace: dict = {}
    spectra = extract_image(path, trace=trace)
    try:
        assessed = quality.assess(trace, load_darkness(str(path)))
    except Exception as error:  # noqa: BLE001 - a failed check shouldn't hide the result
        assessed = {"score": None, "grade": "unknown", "missed": [],
                    "issues": [{"points": 0, "reason": f"The quality check couldn't run ({type(error).__name__})."}]}
    calibration = trace.get("calibration") or trace.get("rough_calibration")
    missed = assessed.pop("missed", None) or []

    panels_out = []
    readings = trace.get("readings") or [([], [], [])] * len(trace.get("panels", []))
    for index, (panel, (sticks, labels, other_text)) in enumerate(zip(trace.get("panels", []), readings)):
        label_rows = []
        for label in labels:
            row = {"value": label.value, "x": label.centre_x, "adduct": label.adduct}
            if calibration is not None:
                stick = _nearest_stick(sticks, calibration.column(label.value))
                if stick is not None:
                    row["stick_x"] = stick.x
                    row["stick_top"] = stick.top_row
                    row["residual_da"] = label.value - calibration.mz(stick.x)
            label_rows.append(row)
        spectrum = spectra[index] if index < len(spectra) else None
        panels_out.append(
            {
                "box": asdict(panel),
                "baseline": panel.baseline,
                "sticks": [asdict(s) for s in sticks],
                "labels": label_rows,
                "other_text": other_text,
                "spectrum_id": spectrum.spectrum_id if spectrum else None,
                "missed": missed[index] if index < len(missed) else [],
            }
        )

    def cal(c):
        return None if c is None else {"slope": c.slope, "intercept": c.intercept}

    out_spectra = []
    for s in spectra:
        panel = next((p for p in panels_out if p["spectrum_id"] == s.spectrum_id), None)
        printed_values = [l["value"] for l in (panel or {}).get("labels", []) if "stick_x" in l]
        out_spectra.append(
            {
                "id": s.spectrum_id,
                "metadata": s.metadata,
                "peaks": [[float(mz), float(i)] for mz, i in s.peaks],
                # True where the m/z came from a printed label rather than pixels.
                "printed": [any(abs(mz - v) < 5e-4 for v in printed_values) for mz, _ in s.peaks],
                "mgf": format_spectrum(s),
            }
        )

    return {
        "image_size": trace.get("image_size"),
        "ticks": trace.get("ticks", []),
        "tick_readings": [{"x": x, "value": v} for x, v in trace.get("tick_readings", [])],
        "calibration_source": trace.get("calibration_source"),
        "rough_calibration": cal(trace.get("rough_calibration")),
        "calibration": cal(trace.get("calibration")),
        "quality": assessed,
        "panels": panels_out,
        "spectra": out_spectra,
    }


# ---------------------------------------------------------------- PDFs


def split_pdf(data: bytes, filename: str) -> dict:
    """Every spectrum figure in a PDF, as PNG data URLs ready to read."""
    from biohack.web import documents

    _check_size(data)
    if not documents.is_pdf(data):
        raise ValueError("not a PDF")
    figures, pages = documents.figures_from_pdf(data)
    stem = clean_stem(filename)
    out = []
    for figure in figures:
        buffer = io.BytesIO()
        figure.image.save(buffer, format="PNG", optimize=True)
        out.append(
            {
                "name": f"{stem}-p{figure.page}-fig{figure.index}.png",
                "page": figure.page,
                "panels": figure.panels,
                "png": "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii"),
            }
        )
    return {"pages": pages, "figures": out}


# ---------------------------------------------------------------- formula


def formula(spectrum: dict) -> dict:
    """Molecular formulas that fit a spectrum's precursor and fragments.

    `spectrum` is {"metadata": {...}, "peaks": [[mz, intensity], ...],
    "printed": [bool, ...]} as `read_figure` returns it.
    """
    import numpy as np

    from biohack.identify import denovo as engine
    from biohack.identify.pipeline import query_from_block

    meta = {str(k): str(v) for k, v in (spectrum.get("metadata") or {}).items()}
    peaks = spectrum.get("peaks") or []
    if not peaks:
        return {"error": "This spectrum has no peaks."}
    if len(peaks) > 2000:
        raise ValueError("too many peaks")
    mz = np.array([float(p[0]) for p in peaks])
    intensity = np.array([float(p[1]) for p in peaks])
    printed = spectrum.get("printed") or [False] * mz.size
    printed = np.array([bool(x) for x in printed][: mz.size] + [False] * max(0, mz.size - len(printed)))
    query = query_from_block(meta, mz, intensity)  # sorts by m/z
    if query.precursor is None:
        return {"error": "No precursor mass could be found."}
    started = time.perf_counter()
    result = engine.analyse(
        engine.DenovoQuery(
            precursor=query.precursor,
            precursor_text=(meta.get("PEPMASS", "").split() or [f"{query.precursor:.4f}"])[0],
            stated=query.precursor_stated,
            positive=query.positive,
            adduct=meta.get("ADDUCT", ""),
            formula=query.formula,
            mz=query.mz,
            intensity=query.intensity,
            printed=printed[np.argsort(mz)],
        )
    )
    result["seconds"] = round(time.perf_counter() - started, 2)
    return result


# ---------------------------------------------------------------- health


def health() -> dict:
    """What this server can do right now."""
    ocr = pdf = False
    try:
        import pytesseract

        import biohack.extract.text  # noqa: F401 - finds Tesseract outside PATH

        pytesseract.get_tesseract_version()
        ocr = True
    except Exception:  # noqa: BLE001
        pass
    try:
        import pypdfium2  # noqa: F401

        pdf = True
    except Exception:  # noqa: BLE001
        pass
    return {"ok": ocr, "ocr": ocr, "pdf": pdf, "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024)}
