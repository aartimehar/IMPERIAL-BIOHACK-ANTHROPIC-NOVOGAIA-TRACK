"""How far to trust each answer: confidence tiers, measured rather than asserted.

Every spectrum gets an answer, but the answers are not equally good. A
library spectrum that matches with cosine 0.9 at the printed precursor is a
different kind of evidence from a candidate structure whose predicted
fragments happen to land near half the peaks.

The tier of an answer depends only on what the identifier already knows when
it decides: which route won, its score, and whether the precursor was printed.
How often each tier is right is then measured on held-out library spectra,
degraded the way the images degrade a spectrum (see `evaluate.py`), so a
tier's label comes with a number:

    uv run biohack-identify --calibrate

The two halves of the test mirror the two situations in the challenge:

- "library-known": the compound has other spectra in the library, so the
  library route can find it (`evaluate_pipeline`).
- "candidate-only": every spectrum of the compound is hidden and its
  structure joins the candidate list, so only the fallback can find it
  (`evaluate_candidate_path`).

Each is run with the precursor printed and without it, because about four in
five challenge figures print none.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TIERS = ("high", "medium", "low")
TIER_TEXT = {
    "high": "Library match, cosine 0.8 or more, at the printed precursor",
    "medium": "Library match without a printed precursor, or cosine 0.7-0.8 with one",
    "low": "Weaker library match, analogue, or candidate structure: a lead, not an answer",
    "none": "No answer",
}
CALIBRATION_PATH = Path("outputs/confidence.json")

# Cut-offs on the identifier's own score, chosen from the calibration run
# (`--calibrate`, 660 trials). Library cosine predicts correctness well, and
# a printed precursor adds about ten points at every score. The candidate
# route's score barely does: candidates were right 13-31% of the time
# whatever they scored, so no candidate answer is rated above "low".
HIGH_LIBRARY_SCORE = 0.80
MEDIUM_LIBRARY_SCORE = 0.70


def tier(source: str, score: float, precursor_stated: bool = True) -> str:
    """Confidence tier for one answer, from the facts the identifier used."""
    if source in ("", "none"):
        return "none"
    if source == "library":
        if score >= HIGH_LIBRARY_SCORE:
            return "high" if precursor_stated else "medium"
        if score >= MEDIUM_LIBRARY_SCORE and precursor_stated:
            return "medium"
    return "low"  # weak library hits, analogues and candidate structures


# ---------------------------------------------------------------- calibration


def collect(library, candidates, n_library: int = 200, n_candidate: int = 150, seed: int = 0) -> list[dict]:
    """Run the held-out trials and record what each answer was and whether it was right."""
    from biohack.identify.candidates import Candidate
    from biohack.identify.evaluate import (
        _formula_of,
        _HideCompound,
        _HideRow,
        _neutral_mass,
        degrade,
    )
    from biohack.identify.pipeline import Query, _identify_one, _implied_precursor
    from biohack.identify.search import LibrarySearch

    rng = np.random.default_rng(seed)
    search = LibrarySearch(library)
    records: list[dict] = []

    def run(index, mz, intensity, truth, hidden, pool, situation):
        for stated in (True, False):
            query = Query(
                spectrum_id=str(index),
                mz=mz,
                intensity=intensity,
                precursor=float(library.precursor_mz[index]) if stated else _implied_precursor(mz, intensity),
                positive=bool(library.positive[index]) if stated else None,
                precursor_stated=stated,
            )
            result = _identify_one(query, hidden, library, pool)
            records.append(
                {
                    "situation": situation,
                    "precursor_stated": stated,
                    "source": result.source,
                    "score": round(float(result.score), 4),
                    "correct": bool(truth) and result.inchikey14 == truth,
                    "tier": tier(result.source, result.score, stated),
                }
            )

    keys, counts = np.unique(library.inchikeys, return_counts=True)
    repeated = keys[counts >= 2]
    usable = np.flatnonzero(np.isfinite(library.precursor_mz) & np.isin(library.inchikeys, repeated))
    for position, index in enumerate(rng.choice(usable, size=min(n_library, usable.size), replace=False)):
        if position % 25 == 0:
            print(f"  library-known {position}/{n_library}", flush=True)
        mz, intensity = degrade(*library.peaks(int(index)), rng)
        if mz.size < 3:
            continue
        truth = str(library.inchikeys[index]).split("-")[0]
        run(index, mz, intensity, truth, _HideRow(search, int(index)), candidates, "library-known")

    usable = np.flatnonzero(np.isfinite(library.precursor_mz) & (library.smiles != ""))
    for position, index in enumerate(rng.choice(usable, size=min(n_candidate, usable.size), replace=False)):
        if position % 25 == 0:
            print(f"  candidate-only {position}/{n_candidate}", flush=True)
        mz, intensity = degrade(*library.peaks(int(index)), rng)
        if mz.size < 3:
            continue
        truth = str(library.inchikeys[index]).split("-")[0]
        smiles = str(library.smiles[index])
        if not truth or not smiles:
            continue
        pool = candidates + [Candidate("TRUTH", smiles, _neutral_mass(smiles), truth, _formula_of(smiles))]
        run(index, mz, intensity, truth, _HideCompound(search, library.inchikeys[index]), pool, "candidate-only")
    return records


def summarise(records: list[dict]) -> dict:
    """Accuracy per tier, overall and per situation."""

    def rate(rows):
        return {"n": len(rows), "correct": sum(r["correct"] for r in rows),
                "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else None}

    situations = sorted({r["situation"] for r in records})
    by_tier = {}
    for name in (*TIERS, "none"):
        rows = [r for r in records if r["tier"] == name]
        by_tier[name] = {
            **rate(rows),
            "by_situation": {s: rate([r for r in rows if r["situation"] == s]) for s in situations},
        }
    return {
        "method": "held-out library spectra, degraded like an extracted figure; "
        "each tested with and without the printed precursor",
        "trials": len(records),
        "tiers": by_tier,
        "thresholds": {"high_library": HIGH_LIBRARY_SCORE, "medium_library": MEDIUM_LIBRARY_SCORE},
        "text": TIER_TEXT,
    }


def score_bands(records: list[dict], source: str, edges=(0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)) -> list[str]:
    """Accuracy by score band for one route, for choosing the cut-offs."""
    lines = []
    for lo, hi in zip(edges, edges[1:]):
        for stated in (True, False):
            rows = [r for r in records if r["source"] == source and r["precursor_stated"] == stated and lo <= r["score"] < hi]
            if rows:
                ok = sum(r["correct"] for r in rows)
                lines.append(f"  {source:16s} {lo:.1f}-{min(hi, 1):.1f} printed={stated!s:5s} {ok:4d}/{len(rows):<4d} {ok / len(rows):6.1%}")
    return lines


def load_calibration(path: Path = CALIBRATION_PATH) -> dict | None:
    """The last calibration summary, or None if it has not been run here."""
    try:
        return json.loads(Path(path).read_text())["summary"]
    except (OSError, ValueError, KeyError):
        return None
