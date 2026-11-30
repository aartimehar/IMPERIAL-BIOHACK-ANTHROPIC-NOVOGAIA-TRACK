"""Command line: name the molecule behind each extracted spectrum.

    uv run biohack-identify              # write submission_files/structures.csv
    uv run biohack-identify --evaluate   # accuracy on held-out library spectra
    uv run biohack-identify --calibrate  # how often each confidence tier is right
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from biohack.identify import confidence
from biohack.identify.candidates import load_candidates
from biohack.identify.evaluate import evaluate, evaluate_pipeline
from biohack.identify.library import load_index
from biohack.identify.pipeline import identify_all, read_queries, write_structures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--spectra", type=Path, default=Path("submission_files/spectra.mgf"))
    parser.add_argument("--library", type=Path, default=Path("data/ms_database/library.mgf"))
    parser.add_argument("--candidates", type=Path, default=Path("data/candidates/candidates.csv"))
    parser.add_argument("--output", type=Path, default=Path("submission_files/structures.csv"))
    parser.add_argument(
        "--details",
        type=Path,
        default=Path("outputs/identifications.csv"),
        help="also write each answer's route, score and confidence tier here",
    )
    parser.add_argument("--evaluate", action="store_true", help="run the held-out check instead")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help=f"measure how often each confidence tier is right; writes {confidence.CALIBRATION_PATH}",
    )
    parser.add_argument("--n-eval", type=int, default=300)
    arguments = parser.parse_args()

    print("loading library index (built on first run, cached afterwards)...", flush=True)
    library = load_index(arguments.library)
    print(f"  {len(library)} reference spectra", flush=True)

    if arguments.evaluate:
        scores = evaluate(library, n_spectra=arguments.n_eval)
        print(f"search only, held-out spectra tested: {scores['spectra']:.0f}")
        print(f"  top-1 with header:    {scores['top1_with_header']:.1%}")
        print(f"  top-1 without header: {scores['top1_without_header']:.1%}")

        candidates = load_candidates(arguments.candidates)
        whole = evaluate_pipeline(library, candidates, n_spectra=min(arguments.n_eval, 200))
        print(f"whole pipeline, spectra tested: {whole['spectra']:.0f}")
        print(f"  top-1:                      {whole['top1']:.1%}")
        print(f"  lost by preferring candidate: {whole['lost_to_candidate']:.1%}")
        return

    if arguments.calibrate:
        candidates = load_candidates(arguments.candidates)
        records = confidence.collect(library, candidates, n_library=min(arguments.n_eval, 200))
        summary = confidence.summarise(records)
        confidence.CALIBRATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        confidence.CALIBRATION_PATH.write_text(json.dumps({"summary": summary, "records": records}, indent=1))
        print(f"{summary['trials']} trials; accuracy by confidence tier:")
        for name, row in summary["tiers"].items():
            if row["n"]:
                print(f"  {name:7s} {row['correct']:4d}/{row['n']:<4d} {row['accuracy']:6.1%}")
        print("by score band:")
        for source in ("library", "library-analogue", "candidate"):
            for line in confidence.score_bands(records, source):
                print(line)
        print(f"wrote {confidence.CALIBRATION_PATH}")
        return

    queries = read_queries(arguments.spectra)
    print(f"{len(queries)} spectra to identify", flush=True)
    candidates = load_candidates(arguments.candidates)
    print(f"{len(candidates)} candidate structures", flush=True)

    results = identify_all(queries, library, candidates, progress=True)
    write_structures(results, arguments.output)
    stated = {query.spectrum_id: query.precursor_stated for query in queries}
    write_details(results, stated, arguments.details)

    counts = Counter(result.source for result in results)
    named = sum(1 for result in results if result.smiles)
    print(f"wrote {arguments.output}: {named}/{len(results)} named")
    for source, count in counts.most_common():
        print(f"  {source}: {count}")


def write_details(results, stated: dict[str, bool], path: Path) -> None:
    """Each answer's route, score and confidence tier, for the viewer.

    Kept out of `submission_files/` (the answer format has no room for it)
    and under `outputs/`, which git ignores, since the notes name library
    entries.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["spectrum_id", "source", "score", "precursor_stated", "tier", "note"])
        for result in results:
            printed = stated.get(result.spectrum_id, False)
            writer.writerow(
                [
                    result.spectrum_id,
                    result.source,
                    f"{result.score:.4f}",
                    int(printed),
                    confidence.tier(result.source, result.score, printed),
                    result.note,
                ]
            )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
