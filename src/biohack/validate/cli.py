"""Command line: measure the image extractor against figures with known answers.

    uv run biohack-validate                  # 400 synthetic figures, report to docs/validation.md
    uv run biohack-validate --figures 40     # quicker, noisier

Synthetic figures are rendered from library spectra, so they and everything
derived from them stay under cache/ (ignored by git). Only aggregate numbers
are written to the report.
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from biohack.extract.cli import IMAGE_SUFFIXES, MAX_DEFAULT_WORKERS, extract_images
from biohack.extract.mgf import write_mgf
from biohack.extract.text import require_tesseract
from biohack.validate.mgf import MgfSpectrum, read_mgf, sample_library
from biohack.validate.render import STYLES, FigureTruth, PanelTruth, available_fonts, render_figure
from biohack.validate.report import write_report
from biohack.validate.score import HEADER_TOLERANCE, Tally

STACKED_SHARE = 0.15
EXAMPLE_DIR = Path("submission_files/example_submission_files")


def _render_job(job: tuple) -> dict:
    """Render one figure in a worker process. Seeded per figure, so the
    result does not depend on how many workers there are."""
    index, figure_id, spectra, style, seed, out_dir, fonts = job
    rng = np.random.default_rng([seed, index])
    return render_figure(figure_id, spectra, style, rng, Path(out_dir), fonts).to_json()


def render_all(library: Path, n_figures: int, seed: int, image_dir: Path, workers: int | None) -> list[FigureTruth]:
    """Render the synthetic test set and return its ground truth."""
    rng = np.random.default_rng(seed)
    panel_counts = [int(rng.integers(3, 6)) if rng.random() < STACKED_SHARE else 1 for _ in range(n_figures)]
    spectra = sample_library(library, sum(panel_counts), seed)
    fonts = available_fonts()
    workers = workers or min(MAX_DEFAULT_WORKERS, os.cpu_count() or 1)
    jobs, start = [], 0
    for index, n_panels in enumerate(panel_counts):
        chunk = spectra[start : start + n_panels]
        start += n_panels
        jobs.append((index, f"{index + 1:04d}", chunk, STYLES[index % len(STYLES)], seed, str(image_dir), fonts))
    with ProcessPoolExecutor(workers) as pool:
        return [FigureTruth.from_json(data) for data in pool.map(_render_job, jobs, chunksize=4)]


def extract_all(images: list[Path], output: Path, workers: int | None) -> dict[str, MgfSpectrum]:
    """Run the extractor exactly as `biohack-extract` does and read back its MGF."""
    write_mgf(extract_images(images, workers), output)
    return {spectrum.title: spectrum for spectrum in read_mgf(output)}


def score_synthetic(figures: list[FigureTruth], extracted: dict[str, MgfSpectrum]) -> dict[str, dict[str, Tally]]:
    """Tally results overall, per plot style and per hard case."""
    groups: dict[str, dict[str, Tally]] = {"style": {}, "case": {}, "all": {"All": Tally()}}
    for figure in figures:
        tallies = [groups["all"]["All"], groups["style"].setdefault(figure.style, Tally())]
        tallies += [groups["case"].setdefault(tag, Tally()) for tag in figure.tags]
        for panel in figure.panels:
            for tally in tallies:
                tally.add(panel, extracted.get(panel.spectrum_id))
    return groups


def score_examples(work_dir: Path, workers: int | None) -> Tally | None:
    """Score the six invented example figures against the example MGF."""
    images = sorted(p for p in (EXAMPLE_DIR / "example_spectra").glob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    answers = EXAMPLE_DIR / "spectra.mgf"
    if not images or not answers.exists():
        return None
    extracted = extract_all(images, work_dir / "examples.mgf", workers)
    tally = Tally()
    for answer in read_mgf(answers):
        header = {key: value for key, value in answer.metadata.items() if key in HEADER_TOLERANCE}
        peaks = [(mz, intensity) for mz, intensity in answer.peaks]
        # The example MGF lists fewer peaks than its figures show, so an
        # extra extracted peak is not evidence of a spurious one.
        tally.add(PanelTruth(answer.title, peaks, header=header), extracted.get(answer.title), check_spurious=False)
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", type=int, default=400, help="synthetic figures to render")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--library", type=Path, default=Path("data/ms_database/library.mgf"))
    parser.add_argument("--work-dir", type=Path, default=Path("cache/validation"))
    parser.add_argument("--report", type=Path, default=Path("docs/validation.md"))
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: up to 8)")
    arguments = parser.parse_args()
    require_tesseract()

    image_dir = arguments.work_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for stale in image_dir.iterdir():
        stale.unlink()

    figures = render_all(arguments.library, arguments.figures, arguments.seed, image_dir, arguments.workers)
    truth_path = arguments.work_dir / "truth.json"
    truth_path.write_text(json.dumps([figure.to_json() for figure in figures]))
    print(f"rendered {len(figures)} figures to {image_dir}")

    images = [image_dir / figure.file_name for figure in figures]
    extracted = extract_all(images, arguments.work_dir / "extracted.mgf", arguments.workers)
    groups = score_synthetic(figures, extracted)
    examples = score_examples(arguments.work_dir, arguments.workers)

    write_report(arguments.report, groups, examples, len(figures), arguments.seed)
    overall = groups["all"]["All"]
    print(
        f"{overall.found}/{overall.drawn} drawn peaks found, "
        f"{overall.spurious}/{overall.reported} reported peaks spurious; report in {arguments.report}"
    )


if __name__ == "__main__":
    main()
