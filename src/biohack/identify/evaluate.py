"""Measure how often identification is right, using the library as truth.

The challenge spectra have no answer key, so accuracy is measured on
library spectra instead: hide some, degrade them the way our extractor
degrades a figure, and see whether they are found again.

The degradation is the point. A library spectrum read straight back out of
the library would be matched perfectly and tell us nothing, so each test
spectrum is put through what the images do to a spectrum: only the strong
peaks are drawn, weak ones are measured from pixels and come back with
tenths-of-a-Dalton error, and the header is often missing.
"""

from __future__ import annotations

import numpy as np

from biohack.identify.library import Library
from biohack.identify.candidates import Candidate
from biohack.identify.pipeline import Query, _identify_one, _implied_precursor
from biohack.identify.search import LibrarySearch

# Peaks below this fraction of the tallest are usually too small to label,
# so their m/z comes from a pixel position rather than printed text.
from biohack.identify.search import LABELLED_INTENSITY

LABEL_THRESHOLD = LABELLED_INTENSITY
PIXEL_ERROR = 0.25  # Da, typical for a peak measured off the plot


def degrade(
    mz: np.ndarray, intensity: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Make a library spectrum look like one read off a figure."""
    keep = intensity >= 0.01  # below this nothing is drawn at all
    mz, intensity = mz[keep].copy(), intensity[keep].copy()
    if mz.size == 0:
        return mz, intensity
    unlabelled = intensity < LABEL_THRESHOLD
    mz[unlabelled] += rng.normal(0.0, PIXEL_ERROR, unlabelled.sum())
    order = np.argsort(mz)
    return mz[order], intensity[order]


def evaluate(
    library: Library,
    n_spectra: int = 300,
    seed: int = 0,
) -> dict[str, float]:
    """Report top-1 accuracy on degraded, held-out library spectra.

    The spectrum being tested is hidden from the search, so a hit has to
    come from a *different* measurement of the same compound. That is the
    honest question -- can this compound be recognised at all -- rather
    than whether we can find the exact row we started from. Only compounds
    the library measured more than once can be tested this way.
    """
    rng = np.random.default_rng(seed)
    search = LibrarySearch(library)
    # Only compounds with another measurement left in the library.
    keys, counts = np.unique(library.inchikeys, return_counts=True)
    repeated = set(keys[counts >= 2].tolist())
    usable = np.flatnonzero(
        np.isfinite(library.precursor_mz)
        & np.isin(library.inchikeys, list(repeated))
    )
    chosen = rng.choice(usable, size=min(n_spectra, usable.size), replace=False)

    correct = correct_without_header = attempted = 0
    for index in chosen:
        mz, intensity = library.peaks(int(index))
        mz, intensity = degrade(mz, intensity, rng)
        if mz.size < 3:
            continue
        attempted += 1
        truth = str(library.inchikeys[index]).split("-")[0]

        blocked = np.arange(len(library)) == index
        for with_header in (True, False):
            # Without a header the pipeline does not give up on a precursor:
            # it guesses one from the heaviest visible peak and widens the
            # window to suit. The test does the same, so the number means
            # "a figure that printed no header", not "no precursor at all".
            precursor = (
                float(library.precursor_mz[index]) if with_header else _implied_precursor(mz, intensity)
            )
            matches = search.search(
                mz,
                intensity,
                precursor=precursor,
                positive=bool(library.positive[index]) if with_header else None,
                precursor_tolerance=0.6 if with_header else 3.0,
            )
            hit = search.best_compound([m for m in matches if not blocked[m.index]])
            if hit is None:
                continue
            found = str(library.inchikeys[hit.index]).split("-")[0]
            if found == truth:
                if with_header:
                    correct += 1
                else:
                    correct_without_header += 1

    return {
        "spectra": attempted,
        "top1_with_header": correct / attempted if attempted else 0.0,
        "top1_without_header": correct_without_header / attempted if attempted else 0.0,
    }


def evaluate_pipeline(
    library: Library,
    candidates: list[Candidate],
    n_spectra: int = 200,
    seed: int = 0,
    with_formula: bool = False,
) -> dict[str, float]:
    """Test the whole decision, not just the search.

    Library search and the candidate fallback are each reasonable on their
    own; what is unproven is the rule that chooses between them. These
    spectra all have a correct answer *in the library*, so any time the
    candidate path wins here it has overridden a hit it should not have.
    That is the number this reports.
    """
    rng = np.random.default_rng(seed)
    search = LibrarySearch(library)
    keys, counts = np.unique(library.inchikeys, return_counts=True)
    repeated = set(keys[counts >= 2].tolist())
    usable = np.flatnonzero(
        np.isfinite(library.precursor_mz) & np.isin(library.inchikeys, list(repeated))
    )
    chosen = rng.choice(usable, size=min(n_spectra, usable.size), replace=False)

    attempted = correct = overridden = 0
    for index in chosen:
        mz, intensity = library.peaks(int(index))
        mz, intensity = degrade(mz, intensity, rng)
        if mz.size < 3:
            continue
        attempted += 1
        truth = str(library.inchikeys[index]).split("-")[0]

        query = Query(
            spectrum_id=str(index),
            mz=mz,
            intensity=intensity,
            precursor=float(library.precursor_mz[index]),
            positive=bool(library.positive[index]),
            formula=str(library.formulas[index]) if with_formula else "",
        )
        hidden = _HideRow(search, int(index))
        result = _identify_one(query, hidden, library, candidates)
        if result.inchikey14 == truth:
            correct += 1
        elif result.source == "candidate":
            overridden += 1

    return {
        "spectra": attempted,
        "top1": correct / attempted if attempted else 0.0,
        "lost_to_candidate": overridden / attempted if attempted else 0.0,
    }


class _HideRow:
    """A search that pretends one library row is not there."""

    def __init__(self, search: LibrarySearch, hidden: int):
        self._search = search
        self._hidden = hidden
        self.library = search.library

    def search(self, *args, **kwargs):
        return [m for m in self._search.search(*args, **kwargs) if m.index != self._hidden]

    def best_compound(self, matches):
        return self._search.best_compound(matches)


def evaluate_candidate_path(
    library: Library,
    candidates: list[Candidate],
    n_spectra: int = 150,
    seed: int = 0,
    with_formula: bool = False,
) -> dict[str, float]:
    """Test the case the library cannot answer at all.

    `evaluate_pipeline` only ever shows what the candidate fallback costs,
    because every spectrum it tests has a library answer to lose. This is
    the other half: the compound is removed from the library entirely and
    added to the candidate list, so the fallback is the only route to a
    right answer. Between them the two tests bracket the threshold that
    decides which path to believe.
    """
    from biohack.identify.candidates import Candidate as _Candidate

    rng = np.random.default_rng(seed)
    search = LibrarySearch(library)
    usable = np.flatnonzero(np.isfinite(library.precursor_mz) & (library.smiles != ""))
    chosen = rng.choice(usable, size=min(n_spectra, usable.size), replace=False)

    attempted = correct = via_candidate = 0
    for index in chosen:
        mz, intensity = library.peaks(int(index))
        mz, intensity = degrade(mz, intensity, rng)
        if mz.size < 3:
            continue
        truth = str(library.inchikeys[index]).split("-")[0]
        smiles = str(library.smiles[index])
        if not truth or not smiles:
            continue
        attempted += 1

        # The compound exists only as a structure, as if it had never been
        # measured: every spectrum of it is hidden, and it joins the
        # candidate list instead.
        hidden = _HideCompound(search, library.inchikeys[index])
        with_truth = candidates + [
            _Candidate("TRUTH", smiles, _neutral_mass(smiles), truth, _formula_of(smiles))
        ]
        query = Query(
            spectrum_id=str(index),
            mz=mz,
            intensity=intensity,
            precursor=float(library.precursor_mz[index]),
            positive=bool(library.positive[index]),
            formula=str(library.formulas[index]) if with_formula else "",
        )
        result = _identify_one(query, hidden, library, with_truth)
        if result.inchikey14 == truth:
            correct += 1
        if result.source == "candidate":
            via_candidate += 1

    return {
        "spectra": attempted,
        "top1": correct / attempted if attempted else 0.0,
        "used_candidate_path": via_candidate / attempted if attempted else 0.0,
    }


def _formula_of(smiles: str) -> str:
    """Molecular formula of a SMILES string, normalised for comparison."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    from biohack.identify.candidates import _normalise_formula

    molecule = Chem.MolFromSmiles(smiles)
    return _normalise_formula(CalcMolFormula(molecule)) if molecule is not None else ""


def _neutral_mass(smiles: str) -> float:
    """Monoisotopic mass of a SMILES string, or NaN if it will not parse."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt

    molecule = Chem.MolFromSmiles(smiles)
    return float(ExactMolWt(molecule)) if molecule is not None else float("nan")


class _HideCompound:
    """A search that pretends every spectrum of one compound is missing."""

    def __init__(self, search: LibrarySearch, inchikey: str):
        self._search = search
        self._hidden = search.library.inchikeys == inchikey
        self.library = search.library

    def search(self, *args, **kwargs):
        return [m for m in self._search.search(*args, **kwargs) if not self._hidden[m.index]]

    def best_compound(self, matches):
        return self._search.best_compound(matches)
