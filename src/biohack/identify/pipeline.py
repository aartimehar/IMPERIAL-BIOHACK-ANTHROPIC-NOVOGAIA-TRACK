"""Decide what molecule each extracted spectrum is.

The library is tried first, since a direct spectral match is the strongest
evidence available. When nothing in the library looks convincing, the
structures in `data/candidates/` are tried instead by predicting their
fragments. A guess costs nothing if it is wrong, so something is written
for every spectrum that has any usable information at all.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from biohack.identify.candidates import Candidate, best_candidate, load_candidates
from biohack.identify.library import Library, parse_mgf
from biohack.identify.search import LibrarySearch

# A library hit at least this good is taken as the answer outright.
STRONG_LIBRARY_SCORE = 0.60
# A candidate structure must explain at least this much of the spectrum
# before it is allowed to displace a library hit. Swept from 0.3 to 0.8
# against both halves of the question -- what the fallback costs when the
# library had the answer (evaluate_pipeline) and what it wins when the
# library did not (evaluate_candidate_path). Anything from 0.3 to 0.7 gave
# the same result, because the comparative rule below does the real work;
# this sits in the middle of that flat range.
MIN_CANDIDATE_SCORE = 0.50


@dataclass
class Identification:
    """What one spectrum was identified as, and on what grounds."""

    spectrum_id: str
    smiles: str = ""
    inchikey14: str = ""
    source: str = "none"  # library | library-analogue | candidate | none
    score: float = 0.0
    note: str = ""


@dataclass
class Query:
    """One spectrum read back out of our own MGF file."""

    spectrum_id: str
    mz: np.ndarray
    intensity: np.ndarray
    precursor: float | None
    positive: bool | None
    formula: str = ""  # molecular formula, where the figure printed one
    precursor_stated: bool = True
    """False when the precursor was guessed from the peaks, not printed.

    This needs its own flag rather than being inferred from `precursor is
    None`: a guess is filled in for every spectrum that lacks one, so by
    the time the search runs the two cases are indistinguishable without
    it, and a guess would be trusted to the same few decimals as a value
    read off the page.
    """


def read_queries(path: str | Path) -> list[Query]:
    """Read extracted spectra, inferring a precursor where none was printed."""
    return [query_from_block(*block) for block in parse_mgf(path)]


def query_from_block(metadata: dict[str, str], mz: np.ndarray, intensity: np.ndarray) -> Query:
    """Turn one MGF block's header and peaks into a search query."""
    mz, intensity = np.asarray(mz, float), np.asarray(intensity, float)
    order = np.argsort(mz)
    mz, intensity = mz[order], intensity[order]

    precursor = _stated_precursor(metadata)
    stated = precursor is not None
    if precursor is None:
        precursor = _implied_precursor(mz, intensity)

    ion_mode = metadata.get("IONMODE", "").lower()
    charge = metadata.get("CHARGE", "")
    positive = None
    if ion_mode.startswith("pos") or charge.endswith("+"):
        positive = True
    elif ion_mode.startswith("neg") or charge.endswith("-"):
        positive = False

    return Query(
        metadata.get("TITLE", "?"),
        mz,
        intensity,
        precursor,
        positive,
        formula=metadata.get("FORMULA", ""),
        precursor_stated=stated,
    )


def _stated_precursor(metadata: dict[str, str]) -> float | None:
    """The precursor the figure printed, if it printed one."""
    raw = metadata.get("PEPMASS")
    if not raw:
        return None
    try:
        return float(raw.split()[0])
    except (ValueError, IndexError):
        return None


def _implied_precursor(mz: np.ndarray, intensity: np.ndarray) -> float | None:
    """Guess the precursor as the heaviest peak that is more than noise.

    Most MS/MS spectra show some surviving precursor, so the top of the mass
    range is usually it. This is a guess, and is treated as one: the search
    keeps a wide precursor window when the figure did not state a value.
    """
    if mz.size == 0:
        return None
    visible = mz[intensity >= 0.02]
    return float(visible.max()) if visible.size else float(mz.max())


def identify_all(
    queries: list[Query],
    library: Library,
    candidates: list[Candidate] | None = None,
    progress: bool = False,
) -> list[Identification]:
    """Identify every query spectrum."""
    search = LibrarySearch(library)
    candidates = candidates if candidates is not None else []
    results = []

    for position, query in enumerate(queries):
        if progress and position % 100 == 0:
            print(f"  {position}/{len(queries)}", flush=True)
        results.append(_identify_one(query, search, library, candidates))
    return results


def _identify_one(
    query: Query, search: LibrarySearch, library: Library, candidates: list[Candidate]
) -> Identification:
    """Identify one spectrum: library first, candidate structures second."""
    result = Identification(query.spectrum_id)
    if query.mz.size == 0:
        return result

    # A printed precursor is precise to a few decimals; a guessed one is
    # only as good as "the heaviest peak is probably the precursor".
    stated = query.precursor_stated
    matches = search.search(
        query.mz,
        query.intensity,
        precursor=query.precursor,
        positive=query.positive,
        precursor_tolerance=0.6 if stated else 3.0,
        formula=query.formula,
    )
    best = search.best_compound(matches)

    if best is not None and best.score >= STRONG_LIBRARY_SCORE and not best.shifted:
        return _from_library(query.spectrum_id, library, best)

    candidate_hit = None
    if candidates and query.precursor is not None:
        candidate_hit = best_candidate(
            candidates,
            query.mz,
            query.intensity,
            query.precursor,
            query.positive,
            formula=query.formula,
        )

    if candidate_hit is not None:
        candidate, candidate_score, adduct = candidate_hit
        # A candidate wins only against a library hit that is itself weak or
        # merely an analogue, and only if it explains more than that hit did.
        library_is_soft = best is None or best.shifted
        if candidate_score >= MIN_CANDIDATE_SCORE and library_is_soft:
            if best is None or candidate_score > best.score:
                return Identification(
                    query.spectrum_id,
                    smiles=candidate.smiles,
                    inchikey14=candidate.inchikey14,
                    source="candidate",
                    score=candidate_score,
                    note=f"{candidate.candidate_id} as {adduct}",
                )

    if best is not None and best.score > 0:
        return _from_library(query.spectrum_id, library, best)
    return result


def _from_library(spectrum_id: str, library: Library, match) -> Identification:
    """Build a result from a library row."""
    inchikey = str(library.inchikeys[match.index])
    return Identification(
        spectrum_id,
        smiles=str(library.smiles[match.index]),
        inchikey14=inchikey.split("-")[0] if inchikey else "",
        source="library-analogue" if match.shifted else "library",
        score=match.score,
        note=str(library.titles[match.index]),
    )


def write_structures(results: list[Identification], path: str | Path) -> None:
    """Write submission_files/structures.csv."""
    lines = ["spectrum_id,smiles,inchikey14"]
    for result in results:
        smiles = result.smiles if "," not in result.smiles else f'"{result.smiles}"'
        lines.append(f"{result.spectrum_id},{smiles},{result.inchikey14}")
    Path(path).write_text("\n".join(lines) + "\n")
