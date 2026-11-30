"""Compare extracted spectra with the spectra that were drawn.

Peaks are paired one-to-one, closest first. A drawn peak counts as *found*
when an extracted peak lies within `FOUND_DA` of it (the stick was seen), and
as *exact* when it lies within `EXACT_DA` (its mass was read correctly, which
in practice means its label was read). An extracted peak with no drawn peak
within `FOUND_DA` is *spurious*.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from biohack.validate.mgf import MgfSpectrum
from biohack.validate.render import PanelTruth

FOUND_DA = 0.5
EXACT_DA = 0.01
# Header fields compared, and how close a numeric field must be to count.
HEADER_TOLERANCE = {
    "PEPMASS": 0.00051,
    "COLLISION_ENERGY": 0.051,
    "RTINSECONDS": 0.31,  # the figure prints minutes to two decimals
    "SCANS": 0.0,
    "IONMODE": None,
    "ADDUCT": None,
    "FORMULA": None,
}


@dataclass
class Tally:
    """Running totals for one group of spectra (a style, a hard case, ...)."""

    spectra: int = 0
    spectra_found: int = 0
    drawn: int = 0
    found: int = 0
    distinct: int = 0  # drawn peaks with a stick of their own on screen
    distinct_found: int = 0
    exact: int = 0
    reported: int = 0
    spurious: int = 0
    labelled: int = 0
    labelled_exact: int = 0
    mz_error: list[float] = field(default_factory=list)  # Da, found peaks
    ppm_error: list[float] = field(default_factory=list)
    labelled_mz_error: list[float] = field(default_factory=list)
    unlabelled_mz_error: list[float] = field(default_factory=list)
    intensity_error: list[float] = field(default_factory=list)  # fraction of base peak
    header_printed: dict[str, int] = field(default_factory=dict)
    header_correct: dict[str, int] = field(default_factory=dict)
    header_invented: dict[str, int] = field(default_factory=dict)

    def add(self, truth: PanelTruth, extracted: MgfSpectrum | None, check_spurious: bool = True) -> None:
        """Score one spectrum. `extracted` is None if the extractor produced no block."""
        self.spectra += 1
        self.drawn += len(truth.peaks)
        self.labelled += len(truth.labelled)
        peaks = extracted.peaks if extracted else []
        metadata = extracted.metadata if extracted else {}
        if extracted is not None and peaks:
            self.spectra_found += 1

        pairs = match_peaks([mz for mz, _ in truth.peaks], [mz for mz, _ in peaks], FOUND_DA)
        labelled = set(truth.labelled)
        merged = set(truth.merged)
        self.distinct += sum(mz not in merged for mz, _ in truth.peaks)
        for truth_index, extracted_index in pairs:
            true_mz, true_intensity = truth.peaks[truth_index]
            got_mz, got_intensity = peaks[extracted_index]
            error = abs(got_mz - true_mz)
            self.found += 1
            self.distinct_found += true_mz not in merged
            self.exact += error <= EXACT_DA
            self.mz_error.append(error)
            self.ppm_error.append(1e6 * error / true_mz)
            self.intensity_error.append(abs(got_intensity - true_intensity))
            if true_mz in labelled:
                self.labelled_mz_error.append(error)
                self.labelled_exact += error <= EXACT_DA
            else:
                self.unlabelled_mz_error.append(error)
        if check_spurious:
            self.reported += len(peaks)
            self.spurious += len(peaks) - len(pairs)

        for key, tolerance in HEADER_TOLERANCE.items():
            printed, got = truth.header.get(key), metadata.get(key)
            if printed is None:
                if got is not None:
                    self.header_invented[key] = self.header_invented.get(key, 0) + 1
                continue
            self.header_printed[key] = self.header_printed.get(key, 0) + 1
            if got is not None and _same(printed, got, tolerance):
                self.header_correct[key] = self.header_correct.get(key, 0) + 1


def match_peaks(truth_mz: list[float], extracted_mz: list[float], tolerance: float) -> list[tuple[int, int]]:
    """Pair drawn and extracted peaks one-to-one, closest pairs first."""
    if not truth_mz or not extracted_mz:
        return []
    truth_array, extracted_array = np.asarray(truth_mz), np.asarray(extracted_mz)
    distance = np.abs(truth_array[:, None] - extracted_array[None, :])
    candidates = np.argwhere(distance <= tolerance)
    candidates = candidates[np.argsort(distance[candidates[:, 0], candidates[:, 1]], kind="stable")]
    used_truth, used_extracted, pairs = set(), set(), []
    for truth_index, extracted_index in candidates:
        if truth_index in used_truth or extracted_index in used_extracted:
            continue
        used_truth.add(truth_index)
        used_extracted.add(extracted_index)
        pairs.append((int(truth_index), int(extracted_index)))
    return pairs


def _same(printed: str, got: str, tolerance: float | None) -> bool:
    if tolerance is None:
        return "".join(printed.split()).lower() == "".join(got.split()).lower()
    try:
        return abs(float(printed) - float(got)) <= tolerance
    except ValueError:
        return False


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else float("nan")
