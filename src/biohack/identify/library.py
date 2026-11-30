"""Read the reference spectral library and cache it in a fast form.

`data/ms_database/library.mgf` is 436 MB of text holding about 156,000
spectra. Parsing it takes long enough that doing so on every run would be
painful, so it is parsed once into flat NumPy arrays under `cache/`.

Peaks are stored "ragged": every spectrum's peaks end up in one long pair of
arrays, with an offset table saying where each spectrum's slice begins. That
keeps the whole library in a handful of arrays that load in a moment.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

CACHE_PATH = Path("cache/library_index.npz")
# Metadata fields kept from each library entry.
_TEXT_FIELDS = ("TITLE", "SMILES", "INCHIKEY", "FORMULA", "ADDUCT", "IONMODE")


@dataclass
class Library:
    """The reference library, loaded and ready to search."""

    precursor_mz: np.ndarray  # (n,) float32
    positive: np.ndarray  # (n,) bool, True for positive ion mode
    offsets: np.ndarray  # (n + 1,) int64, slice bounds into the peak arrays
    peak_mz: np.ndarray  # (total_peaks,) float32
    peak_intensity: np.ndarray  # (total_peaks,) float32, scaled 0-1
    titles: np.ndarray  # (n,) str
    smiles: np.ndarray
    inchikeys: np.ndarray
    formulas: np.ndarray
    adducts: np.ndarray

    def __len__(self) -> int:
        return self.precursor_mz.size

    def peaks(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (m/z, intensity) for one library spectrum."""
        start, end = self.offsets[index], self.offsets[index + 1]
        return self.peak_mz[start:end], self.peak_intensity[start:end]


def parse_mgf(path: str | Path):
    """Yield (metadata dict, m/z array, intensity array) for each MGF block.

    Written as a plain line scan rather than with a parser library: this file
    is large, and the format is simple enough that the scan is the fast path.
    """
    metadata: dict[str, str] = {}
    mz_values: list[float] = []
    intensities: list[float] = []
    inside = False

    with open(path, "r", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            if line == "BEGIN IONS":
                metadata, mz_values, intensities, inside = {}, [], [], True
            elif line == "END IONS":
                if inside:
                    yield metadata, np.array(mz_values, np.float32), np.array(intensities, np.float32)
                inside = False
            elif not inside:
                continue
            elif "=" in line and not line[0].isdigit():
                key, _, value = line.partition("=")
                metadata[key.strip().upper()] = value.strip()
            else:
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        mz_values.append(float(parts[0]))
                        intensities.append(float(parts[1]))
                    except ValueError:
                        continue


def build_index(mgf_path: str | Path, cache_path: str | Path = CACHE_PATH) -> Library:
    """Parse the library MGF and write the cached index."""
    precursors, positives, counts = [], [], []
    peak_mz_chunks, peak_intensity_chunks = [], []
    text: dict[str, list[str]] = {field: [] for field in _TEXT_FIELDS}

    for metadata, mz_values, intensities in parse_mgf(mgf_path):
        if mz_values.size == 0:
            continue
        try:
            precursor = float(metadata.get("PRECURSOR_MZ") or metadata.get("PEPMASS", "nan").split()[0])
        except (ValueError, IndexError):
            precursor = float("nan")

        peak_order = np.argsort(mz_values)
        mz_values, intensities = mz_values[peak_order], intensities[peak_order]
        tallest = intensities.max()
        if tallest > 0:
            intensities = intensities / tallest

        precursors.append(precursor)
        positives.append(metadata.get("IONMODE", "").lower().startswith("pos"))
        counts.append(mz_values.size)
        peak_mz_chunks.append(mz_values)
        peak_intensity_chunks.append(intensities)
        for field in _TEXT_FIELDS:
            text[field].append(metadata.get(field, ""))

    offsets = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])

    library = Library(
        precursor_mz=np.array(precursors, np.float32),
        positive=np.array(positives, bool),
        offsets=offsets,
        peak_mz=np.concatenate(peak_mz_chunks),
        peak_intensity=np.concatenate(peak_intensity_chunks),
        titles=np.array(text["TITLE"]),
        smiles=np.array(text["SMILES"]),
        inchikeys=np.array(text["INCHIKEY"]),
        formulas=np.array(text["FORMULA"]),
        adducts=np.array(text["ADDUCT"]),
    )

    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_path,
        precursor_mz=library.precursor_mz,
        positive=library.positive,
        offsets=library.offsets,
        peak_mz=library.peak_mz,
        peak_intensity=library.peak_intensity,
        titles=library.titles,
        smiles=library.smiles,
        inchikeys=library.inchikeys,
        formulas=library.formulas,
        adducts=library.adducts,
    )
    return library


def load_index(
    mgf_path: str | Path = "data/ms_database/library.mgf",
    cache_path: str | Path = CACHE_PATH,
) -> Library:
    """Load the cached index, building it first if it is not there yet."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return build_index(mgf_path, cache_path)
    with np.load(cache_path, allow_pickle=False) as stored:
        return Library(**{key: stored[key] for key in stored.files})
