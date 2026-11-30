"""Command line: extract spectra from images into an MGF file.

    uv run biohack-extract                       # every image in data/spectra_images
    uv run biohack-extract path/to/0001.png ...  # just these images
"""

from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from biohack.extract.mgf import write_mgf
from biohack.extract.pipeline import Spectrum, extract_image
from biohack.extract.text import require_tesseract

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
# Each worker holds a few full-size copies of its image, and the largest
# images are over 20 megapixels, so one worker per core can exhaust memory.
MAX_DEFAULT_WORKERS = 8


def _extract_or_none(path: Path) -> list[Spectrum] | None:
    """Extract one image; None on failure, so that one bad image cannot stop the run."""
    try:
        return extract_image(path)
    except Exception as error:  # noqa: BLE001
        print(f"warning: {path.name}: {error!r}", file=sys.stderr)
        return None


def extract_images(images: list[Path], workers: int | None = None) -> list[Spectrum]:
    """Extract every image in parallel and return the spectra in image order.

    An image that fails in a worker is tried once more on its own, because
    the usual cause is running out of memory while other workers are busy.
    If it fails again it yields an empty spectrum.
    """
    workers = workers or min(MAX_DEFAULT_WORKERS, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(_extract_or_none, images, chunksize=4))
    spectra = []
    for path, result in zip(images, results):
        if result is None:
            print(f"retrying {path.name}", file=sys.stderr)
            result = _extract_or_none(path) or [Spectrum(path.stem)]
        spectra.extend(result)
    return spectra


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("images", nargs="*", type=Path, help="image files (default: all)")
    parser.add_argument("--image-dir", type=Path, default=Path("data/spectra_images"))
    parser.add_argument("--output", type=Path, default=Path("submission_files/spectra.mgf"))
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default: up to 8)")
    arguments = parser.parse_args()
    require_tesseract()

    images = arguments.images or sorted(
        path for path in arguments.image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    spectra = extract_images(images, arguments.workers)
    write_mgf(spectra, arguments.output)
    print(f"wrote {len(spectra)} spectra from {len(images)} images to {arguments.output}")


if __name__ == "__main__":
    main()
