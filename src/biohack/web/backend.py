"""What the web viewer shows: the pipeline's working, one stage at a time.

Nothing here re-implements the pipeline. The extractor is run with its
`trace` hook switched on, and the identifier's own search, candidate scoring
and decision function are called directly, so what the page shows is what
the submission files were made from.

Only the standard library is imported at module level. The pipeline's
heavy dependencies (OpenCV, Tesseract, RDKit, SciPy) are imported when
first needed; if one is missing, that stage reports the error and the page
falls back to the files already in `submission_files/`.
"""

from __future__ import annotations

import csv
import threading
import time
import traceback
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
EXAMPLE_DIR = Path("submission_files/example_submission_files")
UPLOAD_DIR = Path("outputs/uploads")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# First bytes of the formats we accept, so a renamed file is refused rather
# than written to disk and handed to the decoder.
_MAGIC = {b"\x89PNG\r\n\x1a\n": ".png", b"\xff\xd8\xff": ".jpg"}


@dataclass(frozen=True)
class Source:
    """One set of images, with the submission files made from them."""

    key: str
    label: str
    images: Path
    mgf: Path
    structures: Path
    targets: Path
    poses: Path | None


SOURCES = {
    "data": Source(
        "data",
        "Challenge images (data/)",
        Path("data/spectra_images"),
        Path("submission_files/spectra.mgf"),
        Path("submission_files/structures.csv"),
        Path("submission_files/targets.csv"),
        Path("submission_files/poses"),
    ),
    "example": Source(
        "example",
        "Invented example spectra (safe to share)",
        EXAMPLE_DIR / "example_spectra",
        EXAMPLE_DIR / "spectra.mgf",
        EXAMPLE_DIR / "structures.csv",
        EXAMPLE_DIR / "targets.csv",
        None,
    ),
    # Figures the viewer's user drops in. There are no submission files to
    # compare against, so every stage here is the live pipeline and nothing
    # else. Kept under `outputs/`, which is git-ignored.
    "upload": Source(
        "upload",
        "Your own spectrum images",
        UPLOAD_DIR,
        UPLOAD_DIR / "none.mgf",
        UPLOAD_DIR / "none.csv",
        UPLOAD_DIR / "none.csv",
        None,
    ),
}
LIBRARY_MGF = Path("data/ms_database/library.mgf")
CANDIDATES_CSV = Path("data/candidates/candidates.csv")
POCKETS_CSV = Path("data/proteins/pockets.csv")
DETAILS_CSV = Path("outputs/identifications.csv")  # written by `biohack-identify`
CALIBRATION_JSON = Path("outputs/confidence.json")  # `biohack-identify --calibrate`
DENOVO_JSON = Path("outputs/denovo_eval.json")  # `python -m biohack.identify.denovo --evaluate`


def source(key: str) -> Source:
    if key not in SOURCES:
        raise KeyError(f"unknown source {key!r}")
    return SOURCES[key]


# ---------------------------------------------------------------- files


def list_images(src: Source) -> list[str]:
    """Image file names in the source folder, sorted."""
    if not src.images.is_dir():
        return []
    return sorted(p.name for p in src.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def image_path(src: Source, name: str) -> Path:
    """Resolve an image name, refusing anything not in the folder listing."""
    if name not in set(list_images(src)):
        raise FileNotFoundError(name)
    return src.images / name


def save_upload(data: bytes, filename: str) -> str:
    """Store one uploaded figure and return the name to open it under.

    The bytes come from whoever has the page open, so the name is rebuilt
    from scratch rather than trusted, and the format is taken from the
    file's own first bytes rather than from its extension.
    """
    if not data:
        raise ValueError("empty upload")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError(f"file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")
    suffix = next((s for magic, s in _MAGIC.items() if data.startswith(magic)), None)
    if suffix is None:
        raise ValueError("not a PNG or JPEG image")

    stem = "".join(c for c in Path(filename).stem if c.isalnum() or c in "-_")[:40] or "upload"
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    name = f"{stem}{suffix}"
    count = 2
    while (UPLOAD_DIR / name).exists():
        name = f"{stem}-{count}{suffix}"
        count += 1
    (UPLOAD_DIR / name).write_bytes(data)
    return name


def read_mgf_text(path: Path) -> dict[str, dict]:
    """Parse an MGF file into {title: {metadata, peaks}} without NumPy."""
    spectra: dict[str, dict] = {}
    if not path.exists():
        return spectra
    metadata: dict[str, str] = {}
    peaks: list[list[float]] = []
    inside = False
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line == "BEGIN IONS":
            metadata, peaks, inside = {}, [], True
        elif line == "END IONS":
            title = metadata.get("TITLE", f"block{len(spectra)}")
            spectra[title] = {"metadata": metadata, "peaks": peaks}
            inside = False
        elif inside and "=" in line and not line[0].isdigit():
            key, _, value = line.partition("=")
            metadata[key.strip().upper()] = value.strip()
        elif inside and line:
            parts = line.split()
            try:
                peaks.append([float(parts[0]), float(parts[1]) if len(parts) > 1 else 1.0])
            except ValueError:
                pass
    return spectra


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        return [{k.strip(): (v or "").strip() for k, v in row.items()} for row in csv.DictReader(handle)]


class _FileCache:
    """Re-read a submission file only when it changes on disk."""

    def __init__(self):
        self._lock = threading.Lock()
        self._store: dict[tuple, tuple[float, object]] = {}

    def get(self, path: Path, reader):
        mtime = path.stat().st_mtime if path.exists() else 0.0
        key = (str(path), reader.__name__)
        with self._lock:
            hit = self._store.get(key)
            if hit and hit[0] == mtime:
                return hit[1]
        value = reader(path)
        with self._lock:
            self._store[key] = (mtime, value)
        return value


_files = _FileCache()


def submitted_spectra(src: Source) -> dict[str, dict]:
    return _files.get(src.mgf, read_mgf_text)


def submitted_structures(src: Source) -> dict[str, dict[str, str]]:
    rows = _files.get(src.structures, read_csv)
    return {row.get("spectrum_id", ""): row for row in rows}


def submitted_targets(src: Source) -> list[dict[str, str]]:
    return _files.get(src.targets, read_csv)


def _read_json(path: Path):
    import json

    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data.get("summary", data) if isinstance(data, dict) else data


def answer_details(src: Source) -> dict[str, dict[str, str]]:
    """Route, score and confidence tier of each submitted answer, if recorded."""
    if src.key != "data":
        return {}
    return {row["spectrum_id"]: row for row in _files.get(DETAILS_CSV, read_csv)}


def calibration() -> dict:
    """Measured accuracy of each confidence tier, and of the formula ranking."""
    from biohack.identify import confidence

    return {
        "tiers": _files.get(CALIBRATION_JSON, _read_json),
        "formula": _files.get(DENOVO_JSON, _read_json),
        "text": confidence.TIER_TEXT,
    }


def ids_for_image(src: Source, name: str) -> list[str]:
    """Spectrum IDs the submitted MGF holds for one image: `0578`, `0578a`..."""
    stem = Path(name).stem
    return [
        title
        for title in submitted_spectra(src)
        if title == stem or (title[:-1] == stem and title[-1:].isalpha())
    ]


# ---------------------------------------------------------------- overview


def overview(src: Source) -> dict:
    """Headline numbers about what the pipeline produced for this source."""
    images = list_images(src)
    spectra = submitted_spectra(src)
    structures = submitted_structures(src)
    targets = submitted_targets(src)

    field_counts: Counter = Counter()
    peak_counts = []
    for entry in spectra.values():
        peak_counts.append(len(entry["peaks"]))
        field_counts.update(k for k in entry["metadata"] if k != "TITLE")
    stacked = Counter(t[:-1] for t in spectra if t[-1:].isalpha())
    named_smiles = sum(1 for r in structures.values() if r.get("smiles"))
    named_any = sum(1 for r in structures.values() if r.get("smiles") or r.get("inchikey14"))

    details = answer_details(src)
    tiers = Counter(details[sid]["tier"] for sid in structures if sid in details)
    routes = Counter(details[sid]["source"] for sid in structures if sid in details)

    peak_counts.sort()
    return {
        "confidence": {
            "recorded": sum(tiers.values()),
            "counts": dict(tiers),
            "sources": dict(routes),
            **calibration(),
        },
        "source": src.key,
        "label": src.label,
        "images": len(images),
        "jpeg": sum(1 for n in images if n.lower().endswith((".jpg", ".jpeg"))),
        "spectra": len(spectra),
        "stacked_images": len(stacked),
        "with_peaks": sum(1 for c in peak_counts if c),
        "median_peaks": peak_counts[len(peak_counts) // 2] if peak_counts else 0,
        "fields": [{"field": k, "count": v} for k, v in field_counts.most_common()],
        "structures_rows": len(structures),
        "structures_named": named_any,
        "structures_smiles": named_smiles,
        "target_guesses": len(targets),
        "targets_covered": len({t.get("target_id") for t in targets if t.get("spectrum_id")}),
        "files": {
            "spectra.mgf": src.mgf.exists(),
            "structures.csv": src.structures.exists(),
            "targets.csv": src.targets.exists(),
        },
    }


# ---------------------------------------------------------------- stage 1-3


_trace_cache: OrderedDict[tuple[str, str], dict] = OrderedDict()
_trace_lock = threading.Lock()
TRACE_CACHE_SIZE = 256


def trace_image(src: Source, name: str) -> dict:
    """Run the extractor on one image and return every intermediate result."""
    key = (src.key, name)
    with _trace_lock:
        if key in _trace_cache:
            _trace_cache.move_to_end(key)
            return _trace_cache[key]

    path = image_path(src, name)
    submitted = {sid: submitted_spectra(src)[sid] for sid in ids_for_image(src, name)}
    result: dict = {"name": name, "submitted": submitted}
    started = time.perf_counter()
    try:
        result.update(_run_extractor(path))
        result["live"] = True
    except Exception as error:  # noqa: BLE001 - shown on the page, not fatal
        result["live"] = False
        result["error"] = f"{type(error).__name__}: {error}"
        result["error_detail"] = traceback.format_exc(limit=4)
    result["seconds"] = round(time.perf_counter() - started, 2)

    with _trace_lock:
        _trace_cache[key] = result
        while len(_trace_cache) > TRACE_CACHE_SIZE:
            _trace_cache.popitem(last=False)
    return result


def _run_extractor(path: Path) -> dict:
    from biohack.extract.mgf import format_spectrum
    from biohack.extract.pipeline import _nearest_stick, extract_image

    trace: dict = {}
    spectra = extract_image(path, trace=trace)
    calibration = trace.get("calibration") or trace.get("rough_calibration")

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
            }
        )

    def cal(c):
        return None if c is None else {"slope": c.slope, "intercept": c.intercept}

    return {
        "image_size": trace.get("image_size"),
        "text_height": trace.get("text_height"),
        "ticks": trace.get("ticks", []),
        "tick_readings": [{"x": x, "value": v} for x, v in trace.get("tick_readings", [])],
        "calibration_source": trace.get("calibration_source"),
        "rough_calibration": cal(trace.get("rough_calibration")),
        "calibration": cal(trace.get("calibration")),
        "panels": panels_out,
        "spectra": [
            {
                "id": s.spectrum_id,
                "metadata": s.metadata,
                "peaks": [[mz, i] for mz, i in s.peaks],
                "mgf": format_spectrum(s),
            }
            for s in spectra
        ],
    }


def spectrum_for(src: Source, spectrum_id: str) -> dict | None:
    """Peaks and header for one spectrum: live trace first, else submitted."""
    with _trace_lock:
        for (key, _), result in reversed(_trace_cache.items()):
            if key != src.key:
                continue
            for s in result.get("spectra", []):
                if s["id"] == spectrum_id:
                    labels = [
                        label["value"]
                        for panel in result.get("panels", [])
                        if panel.get("spectrum_id") == spectrum_id
                        for label in panel["labels"]
                        if "stick_x" in label
                    ]
                    printed = [any(abs(mz - v) < 5e-4 for v in labels) for mz, _ in s["peaks"]]
                    return {"metadata": s["metadata"], "peaks": s["peaks"], "from": "live", "printed": printed}
    entry = submitted_spectra(src).get(spectrum_id)
    if entry is None:
        return None
    return {**entry, "from": "spectra.mgf"}


# ---------------------------------------------------------------- stage 4


class _Reference:
    """The library and candidates, loaded once in the background."""

    def __init__(self):
        self.state = "idle"
        self.message = ""
        self.library = None
        self.search = None
        self.candidates = None
        self._lock = threading.Lock()

    def start(self):
        with self._lock:
            if self.state != "idle":
                return
            if not LIBRARY_MGF.exists():
                self.state, self.message = "missing", f"{LIBRARY_MGF} not found"
                return
            self.state, self.message = "loading", "loading library index"
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from biohack.identify.candidates import load_candidates
            from biohack.identify.library import load_index
            from biohack.identify.search import LibrarySearch

            self.library = load_index(LIBRARY_MGF)
            self.message = "building search matrix"
            self.search = LibrarySearch(self.library)
            self.message = "loading candidate structures"
            self.candidates = load_candidates(CANDIDATES_CSV) if CANDIDATES_CSV.exists() else []
            self.state = "ready"
            self.message = f"{len(self.library):,} reference spectra, {len(self.candidates):,} candidates"
        except Exception as error:  # noqa: BLE001
            self.state, self.message = "error", f"{type(error).__name__}: {error}"


reference = _Reference()


def status() -> dict:
    """What the backend can do right now."""
    checks = {}
    for module in ("numpy", "cv2", "scipy", "pytesseract", "rdkit"):
        try:
            __import__(module)
            checks[module] = True
        except Exception:  # noqa: BLE001
            checks[module] = False
    tesseract = False
    if checks["pytesseract"]:
        try:
            import pytesseract

            pytesseract.get_tesseract_version()
            tesseract = True
        except Exception:  # noqa: BLE001
            pass
    checks["tesseract binary"] = tesseract
    return {
        "reference": {"state": reference.state, "message": reference.message},
        "dependencies": checks,
        # The upload folder is offered even when empty: it is where a figure
        # the viewer's user drops in will land.
        "sources": {
            k: {"label": s.label, "available": s.images.is_dir() or k == "upload", "uploads": k == "upload"}
            for k, s in SOURCES.items()
        },
    }


def molecule_svg(smiles: str, size: int = 260) -> str | None:
    """Draw a structure with RDKit, or return None if it cannot be drawn."""
    if not smiles:
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Draw import rdMolDraw2D

        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        drawer = rdMolDraw2D.MolDraw2DSVG(size, size)
        options = drawer.drawOptions()
        options.clearBackground = False
        options.bondLineWidth = 1.5
        drawer.DrawMolecule(molecule)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()
        return svg[svg.find("<svg") :]
    except Exception:  # noqa: BLE001
        return None


def identify(src: Source, spectrum_id: str) -> dict:
    """Show how one spectrum was identified: search, candidates, decision."""
    spectrum = spectrum_for(src, spectrum_id)
    submitted = submitted_structures(src).get(spectrum_id, {})
    result: dict = {
        "id": spectrum_id,
        "submitted": submitted,
        "submitted_svg": molecule_svg(submitted.get("smiles", "")),
        "reference": {"state": reference.state, "message": reference.message},
    }
    if spectrum is None:
        result["error"] = "no peaks for this spectrum"
        return result
    result["peaks_from"] = spectrum["from"]
    if reference.state != "ready":
        return result

    try:
        result.update(_run_identifier(spectrum))
    except Exception as error:  # noqa: BLE001
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def _run_identifier(spectrum: dict) -> dict:
    import numpy as np

    from biohack.identify import pipeline
    from biohack.identify.candidates import score_candidates

    library, search, candidates = reference.library, reference.search, reference.candidates
    peaks = spectrum["peaks"]
    mz = np.array([p[0] for p in peaks], float)
    intensity = np.array([p[1] for p in peaks], float)
    query = pipeline.query_from_block(spectrum["metadata"], mz, intensity)

    stated = query.precursor_stated
    out: dict = {
        "query": {
            "precursor": query.precursor,
            "precursor_stated": stated,
            "formula": query.formula,
            "positive": query.positive,
            "peaks": [[float(a), float(b)] for a, b in zip(query.mz, query.intensity)],
        },
        "thresholds": {
            "strong_library": pipeline.STRONG_LIBRARY_SCORE,
            "min_candidate": pipeline.MIN_CANDIDATE_SCORE,
            "precursor_window": 0.6 if stated else 3.0,
        },
    }
    if query.mz.size == 0:
        out["decision"] = asdict(pipeline.Identification(query.spectrum_id))
        return out

    # Exactly the calls _identify_one makes, kept so they can be shown.
    matches = search.search(
        query.mz,
        query.intensity,
        precursor=query.precursor,
        positive=query.positive,
        precursor_tolerance=out["thresholds"]["precursor_window"],
        formula=query.formula,
    )
    best = search.best_compound(matches)
    hits = []
    for match in matches[:8]:
        ref_mz, ref_intensity = library.peaks(match.index)
        smiles = str(library.smiles[match.index])
        hits.append(
            {
                "row": match.index,
                "score": match.score,
                "shifted": match.shifted,
                "chosen": best is not None and match.index == best.index,
                "title": str(library.titles[match.index]),
                "smiles": smiles,
                "inchikey14": str(library.inchikeys[match.index]).split("-")[0],
                "formula": str(library.formulas[match.index]),
                "adduct": str(library.adducts[match.index]),
                "precursor": float(library.precursor_mz[match.index]),
                "peaks": [[float(a), float(b)] for a, b in zip(ref_mz, ref_intensity)],
                "svg": molecule_svg(smiles, 200),
            }
        )
    out["library_hits"] = hits
    out["library_considered"] = len(matches)

    scored = []
    if candidates and query.precursor is not None:
        scored = score_candidates(
            candidates,
            query.mz,
            query.intensity,
            query.precursor,
            query.positive,
            formula=query.formula,
        )
    out["candidates_in_mass_window"] = len(scored)
    out["candidate_hits"] = [
        {
            "id": c.candidate_id,
            "score": score,
            "adduct": adduct,
            "mass": c.mass,
            "smiles": c.smiles,
            "inchikey14": c.inchikey14,
            "svg": molecule_svg(c.smiles, 200) if rank < 3 else None,
        }
        for rank, (c, score, adduct) in enumerate(scored[:8])
    ]

    decision = pipeline._identify_one(query, search, library, candidates)
    out["decision"] = asdict(decision)
    out["decision_svg"] = molecule_svg(decision.smiles)
    out["confidence"] = _confidence_of(decision, stated)
    out["explanation"] = _explain(decision, query, best, library)
    return out


def _confidence_of(decision, stated: bool) -> dict:
    from biohack.identify import confidence

    name = confidence.tier(decision.source, decision.score, stated)
    measured = ((calibration().get("tiers") or {}).get("tiers") or {}).get(name)
    return {"tier": name, "text": confidence.TIER_TEXT[name], "measured": measured}


def _explain(decision, query, best, library) -> dict | None:
    """Which fragments of the answer's structure account for which peaks."""
    if not decision.smiles:
        return None
    from biohack.identify.candidates import annotate_peaks

    positive = query.positive
    if positive is None:
        if decision.source == "candidate":
            hint = decision.note
        else:
            hint = str(library.adducts[best.index]) if best is not None else ""
        positive = not hint.rstrip().endswith("-")
    try:
        result = annotate_peaks(decision.smiles, query.mz, query.intensity, query.precursor, positive)
    except Exception as error:  # noqa: BLE001
        return {"error": f"{type(error).__name__}: {error}"}
    result["positive"] = positive
    return result


def denovo(src: Source, spectrum_id: str) -> dict:
    """What the spectrum says with no library and no candidate list."""
    spectrum = spectrum_for(src, spectrum_id)
    if spectrum is None or not spectrum["peaks"]:
        return {"id": spectrum_id, "error": "no peaks for this spectrum"}
    try:
        import numpy as np

        from biohack.identify import denovo as engine
        from biohack.identify.pipeline import query_from_block
    except Exception as error:  # noqa: BLE001
        return {"id": spectrum_id, "error": f"{type(error).__name__}: {error}"}

    meta = spectrum["metadata"]
    mz = np.array([p[0] for p in spectrum["peaks"]], float)
    intensity = np.array([p[1] for p in spectrum["peaks"]], float)
    printed = np.array(spectrum.get("printed") or [False] * mz.size, bool)
    query = query_from_block(meta, mz, intensity)  # sorts by m/z
    if query.precursor is None:
        return {"id": spectrum_id, "error": "no precursor"}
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
    result["id"] = spectrum_id
    result["peaks_from"] = spectrum["from"]
    result["seconds"] = round(time.perf_counter() - started, 2)
    result["evaluation"] = calibration().get("formula")
    return result


# ---------------------------------------------------------------- binders


def binders(src: Source) -> dict:
    """Targets, their pockets, and the spectra guessed to bind each."""
    pockets = {row["target_id"]: row for row in read_csv(POCKETS_CSV)} if src.key == "data" else {}
    structures = submitted_structures(src)
    guesses: dict[str, list] = {}
    for row in submitted_targets(src):
        sid = row.get("spectrum_id", "")
        smiles = structures.get(sid, {}).get("smiles", "")
        guesses.setdefault(row.get("target_id", "?"), []).append(
            {
                "spectrum_id": sid,
                "rank": row.get("rank", ""),
                "smiles": smiles,
                "inchikey14": structures.get(sid, {}).get("inchikey14", ""),
                "svg": molecule_svg(smiles, 180),
            }
        )
    target_ids = sorted(set(pockets) | set(guesses), key=lambda t: (len(t), t))
    targets = []
    for tid in target_ids:
        pose = src.poses / f"target_{tid}.sdf" if src.poses else None
        targets.append(
            {
                "target_id": tid,
                "pocket": pockets.get(tid),
                "guesses": sorted(guesses.get(tid, []), key=lambda g: g["rank"]),
                "pose_file": str(pose) if pose and pose.exists() else None,
            }
        )
    return {"targets": targets}


# ---------------------------------------------------------------- docked poses

PROTEINS_DIR = Path("data/proteins")
REDOCKED_DIR = Path("outputs/poses")  # written by `python -m biohack.web.poses`
POCKET_RADIUS = 6.5  # residues with an atom this close to any pose are shown
_COVALENT = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05, "P": 1.07, "F": 0.57, "CL": 1.02,
    "BR": 1.20, "I": 1.39, "SE": 1.20, "MG": 1.41, "ZN": 1.22, "FE": 1.32,
}


def read_sdf(path: Path) -> dict:
    """First record of a V2000 SDF: atoms, bonds and data fields."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    n_atoms, n_bonds = int(lines[3][0:3]), int(lines[3][3:6])
    atoms = []
    for line in lines[4 : 4 + n_atoms]:
        x, y, z = float(line[0:10]), float(line[10:20]), float(line[20:30])
        atoms.append([line[31:34].strip(), round(x, 3), round(y, 3), round(z, 3)])
    bonds = [
        [int(line[0:3]) - 1, int(line[3:6]) - 1, int(line[6:9])]
        for line in lines[4 + n_atoms : 4 + n_atoms + n_bonds]
    ]
    fields: dict[str, str] = {}
    key = None
    for line in lines[4 + n_atoms + n_bonds :]:
        if line.startswith("$$$$"):
            break
        if line.startswith(">") and "<" in line:
            key = line[line.find("<") + 1 : line.rfind(">")]
        elif key and line.strip():
            fields[key] = line.strip()
            key = None
    return {"name": lines[0].strip(), "atoms": atoms, "bonds": bonds, "fields": fields}


def read_pdb(path: Path) -> list[dict]:
    """Heavy protein and cofactor atoms of a PDB file; waters dropped."""
    atoms = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        record = line[0:6].strip()
        if record not in ("ATOM", "HETATM"):
            continue
        resname = line[17:20].strip()
        if resname in ("HOH", "WAT", "DOD"):
            continue
        element = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
        if element == "H":
            continue
        atoms.append(
            {
                "name": line[12:16].strip(),
                "resname": resname,
                "chain": line[21].strip(),
                "resseq": int(line[22:26]),
                "hetero": record == "HETATM",
                "element": element,
                "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
            }
        )
    return atoms


def _bonded(a: dict, b: dict) -> bool:
    limit = _COVALENT.get(a["element"], 0.8) + _COVALENT.get(b["element"], 0.8) + 0.45
    return sum((p - q) ** 2 for p, q in zip(a["xyz"], b["xyz"])) <= limit * limit


def _bonds_by_distance(atoms: list[dict]) -> list[list[int]]:
    """Covalent bonds inferred from distance, within residues and along the chain."""
    by_residue: dict[tuple, list[int]] = {}
    for i, atom in enumerate(atoms):
        by_residue.setdefault((atom["chain"], atom["resseq"], atom["resname"]), []).append(i)
    bonds = []
    for members in by_residue.values():
        for position, i in enumerate(members):
            for j in members[position + 1 :]:
                if _bonded(atoms[i], atoms[j]):
                    bonds.append([i, j])
    lookup = {(a["chain"], a["resseq"], a["name"]): i for i, a in enumerate(atoms) if not a["hetero"]}
    for (chain, resseq, name), i in lookup.items():
        if name == "C":  # peptide bond to the next residue, when both are shown
            j = lookup.get((chain, resseq + 1, "N"))
            if j is not None and _bonded(atoms[i], atoms[j]):
                bonds.append([i, j])
    return bonds


def _backbone(atoms: list[dict]) -> list[list[list[float]]]:
    """CA traces, one polyline per unbroken chain segment."""
    traces: list[list[list[float]]] = []
    current: list[list[float]] = []
    last = None
    for atom in atoms:
        if atom["hetero"] or atom["name"] != "CA":
            continue
        key = (atom["chain"], atom["resseq"])
        if last and (key[0] != last[0] or key[1] - last[1] > 1) and current:
            traces.append(current)
            current = []
        current.append([round(v, 2) for v in atom["xyz"]])
        last = key
    if current:
        traces.append(current)
    return traces


_scene_cache: dict[tuple, dict] = {}


def poses(src: Source) -> dict:
    """Every guess for every protein, docked, with the pocket around it.

    Rank 1 is the submitted `poses/target_<n>.sdf`. Ranks 2 and 3 are not part
    of the submission; `python -m biohack.web.poses` re-docks them with the
    submission's own settings into `outputs/poses/`.
    """
    if src.key != "data":
        return {"targets": [], "missing": 0, "note": "Docked poses exist only for the challenge targets."}
    pockets = {row["target_id"]: row for row in read_csv(POCKETS_CSV)}
    structures = submitted_structures(src)
    by_target: dict[str, list[dict]] = {}
    for row in submitted_targets(src):
        by_target.setdefault(row.get("target_id", ""), []).append(row)

    out = []
    for tid in sorted(set(pockets) | set(by_target), key=lambda t: (len(t), t)):
        files = []
        for row in sorted(by_target.get(tid, []), key=lambda r: int(r.get("rank") or 9)):
            rank = int(row.get("rank") or 0)
            submitted = src.poses / f"target_{tid}.sdf" if src.poses else None
            redocked = REDOCKED_DIR / f"target_{tid}_rank{rank}.sdf"
            if rank == 1 and submitted is not None and submitted.exists():
                files.append((row, rank, submitted, "submitted pose"))
            elif redocked.exists():
                files.append((row, rank, redocked, "re-docked for display"))
            else:
                files.append((row, rank, None, None))

        signature = (tid,) + tuple(
            (row.get("spectrum_id"), rank, str(path), path.stat().st_mtime if path else 0)
            for row, rank, path, _ in files
        )
        scene = _scene_cache.get(signature)
        if scene is None:
            scene = _target_scene(tid, files, pockets.get(tid))
            _scene_cache[signature] = scene
        result = dict(scene)
        result["poses"] = [
            {
                **pose,
                "smiles": structures.get(pose["spectrum_id"], {}).get("smiles", ""),
                # Only a re-docked pose carries its own score; the submitted
                # rank-1 file has none, and a local re-dock's number would
                # describe a different pose.
                "affinity": pose.get("affinity")
                if pose.get("origin") != "submitted pose"
                else None,
            }
            for pose in scene["poses"]
        ]
        out.append(result)
    missing = sum(1 for t in out for p in t["poses"] if not p.get("atoms"))
    return {
        "targets": out,
        "missing": missing,
        "hint": "Run `uv run python -m biohack.web.poses` to dock ranks 2 and 3." if missing else "",
    }


def _target_scene(tid: str, files: list, pocket: dict | None) -> dict:
    ligands = []
    for row, rank, path, origin in files:
        entry: dict = {"rank": rank, "spectrum_id": row.get("spectrum_id", ""), "origin": origin}
        if path is not None:
            try:
                sdf = read_sdf(path)
                entry.update(atoms=sdf["atoms"], bonds=sdf["bonds"])
                if "affinity_kcal_mol" in sdf["fields"]:
                    entry["affinity"] = float(sdf["fields"]["affinity_kcal_mol"])
            except (OSError, ValueError, IndexError) as error:
                entry["error"] = f"could not read pose: {error}"
        ligands.append(entry)

    residue_atoms: list[dict] = []
    backbone: list = []
    pdb = PROTEINS_DIR / f"target_{tid}.pdb"
    if pdb.exists():
        atoms = read_pdb(pdb)
        backbone = _backbone(atoms)
        anchors = [a[1:] for lig in ligands for a in lig.get("atoms", []) if a[0] != "H"]
        if not anchors and pocket:
            anchors = [[float(pocket["centre_x"]), float(pocket["centre_y"]), float(pocket["centre_z"])]]
        limit = POCKET_RADIUS**2
        near = set()
        for atom in atoms:
            x, y, z = atom["xyz"]
            if any((x - ax) ** 2 + (y - ay) ** 2 + (z - az) ** 2 <= limit for ax, ay, az in anchors):
                near.add((atom["chain"], atom["resseq"], atom["resname"]))
        residue_atoms = [a for a in atoms if (a["chain"], a["resseq"], a["resname"]) in near]

    return {
        "target_id": tid,
        "pocket": None
        if not pocket
        else {
            "centre": [float(pocket["centre_x"]), float(pocket["centre_y"]), float(pocket["centre_z"])],
            "size": [float(pocket["size_x"]), float(pocket["size_y"]), float(pocket["size_z"])],
        },
        "poses": ligands,
        "residues": {
            "atoms": [
                [a["element"], *(round(v, 3) for v in a["xyz"]), f'{a["resname"]} {a["resseq"]}{a["chain"]}', a["name"]]
                for a in residue_atoms
            ],
            "bonds": _bonds_by_distance(residue_atoms),
        },
        "backbone": backbone,
    }
