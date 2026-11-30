"""Measure peak-extraction accuracy without an answer key.

The challenge images come with no ground truth. This recovers one: where
an extracted spectrum matches a library entry very confidently, that entry
is almost certainly the same compound measured properly, so its peak list
can stand in for the truth about ours.

The measurement is biased in a way worth stating plainly — a badly
extracted spectrum matches nothing and so is never measured. It answers
"how accurate are the peaks when identification works", which is the
quantity the rest of the pipeline depends on, and it complements rather
than replaces a synthetic-image harness.

See `docs/extraction_accuracy.md` for the results and what they mean.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from biohack.identify.library import load_index
from biohack.identify.pipeline import read_queries
from biohack.identify.search import LibrarySearch

# Only matches this good are trusted enough to measure against.
TRUST_THRESHOLD = 0.80
# A peak further than this from its supposed partner is a different peak.
PAIR_LIMIT = 0.6  # Da
# Intensity bands reported separately, as (low, high, label).
BANDS = ((0.15, 1.01, "strong (>=15%)"), (0.05, 0.15, "small (5-15%)"), (0.0, 0.05, "faint (<5%)"))


@dataclass
class PeakErrors:
    """Signed m/z errors and the intensity of the peak each came from."""

    error: np.ndarray
    intensity: np.ndarray

    def summary(self, mask: np.ndarray | None = None) -> tuple[int, float, float]:
        """Return (count, median absolute error, 95th percentile)."""
        errors = self.error if mask is None else self.error[mask]
        if errors.size == 0:
            return 0, float("nan"), float("nan")
        return errors.size, float(np.median(np.abs(errors))), float(np.percentile(np.abs(errors), 95))


def collect_errors(spectra_path: str | Path, library_path: str | Path) -> tuple[PeakErrors, int]:
    """Compare extracted peaks with their confidently matched library entry."""
    library = load_index(library_path)
    search = LibrarySearch(library)

    errors: list[float] = []
    intensities: list[float] = []
    trusted = 0

    for query in read_queries(spectra_path):
        if query.mz.size < 4:
            continue
        stated = query.precursor is not None
        matches = search.search(
            query.mz,
            query.intensity,
            precursor=query.precursor,
            positive=query.positive,
            precursor_tolerance=0.6 if stated else 3.0,
        )
        best = search.best_compound(matches)
        if best is None or best.score < TRUST_THRESHOLD or best.shifted:
            continue
        trusted += 1

        reference_mz = np.atleast_1d(library.peaks(best.index)[0])
        for index in range(query.mz.size):
            mz = float(query.mz[index])
            nearest = reference_mz[int(np.argmin(np.abs(reference_mz - mz)))]
            difference = mz - float(nearest)
            if abs(difference) <= PAIR_LIMIT:
                errors.append(difference)
                intensities.append(float(query.intensity[index]))

    return PeakErrors(np.array(errors), np.array(intensities)), trusted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spectra", type=Path, default=Path("submission_files/spectra.mgf"))
    parser.add_argument("--library", type=Path, default=Path("data/ms_database/library.mgf"))
    arguments = parser.parse_args()

    peaks, trusted = collect_errors(arguments.spectra, arguments.library)
    if peaks.error.size == 0:
        print("no confidently matched spectra; nothing to measure")
        return

    print(f"{trusted} spectra matched at >= {TRUST_THRESHOLD:.2f}, {peaks.error.size} peaks compared")
    print(f"median signed error {np.median(peaks.error):+.4f} Da (bias)\n")
    print(f"{'band':18s} {'peaks':>7} {'median |err|':>13} {'95th':>9}")
    for low, high, label in BANDS:
        band = (peaks.intensity >= low) & (peaks.intensity < high)
        count, median, percentile = peaks.summary(band)
        if count:
            print(f"{label:18s} {count:7d} {median:13.4f} {percentile:9.4f}")
    count, median, percentile = peaks.summary()
    print(f"{'all':18s} {count:7d} {median:13.4f} {percentile:9.4f}")


if __name__ == "__main__":
    main()
