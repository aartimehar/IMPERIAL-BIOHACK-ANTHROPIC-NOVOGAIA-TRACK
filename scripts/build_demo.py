"""Build the website's demo workspace from the invented example figures.

    uv run python scripts/build_demo.py

Reads every figure in `submission_files/example_submission_files/example_spectra/`
(invented spectra, safe to publish), works out formulas for each spectrum, and
writes the results with the images to `src/biohack/web/static/demo/`. The site
loads them for "Try the demo", so the demo works instantly and without the API.

Never point this at anything under `data/`: the demo is published.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from biohack.web import api

SOURCE = Path("submission_files/example_submission_files/example_spectra")
TARGET = Path("src/biohack/web/static/demo")

# What each invented example shows off, for the demo's guided tour.
NOTES = {
    "0001.png": "Labelled peaks and a printed precursor: read to four decimals.",
    "0002.png": "A clean plot with a few labels.",
    "0003.png": "A printed molecular formula narrows the formula search.",
    "0004.png": "Three stacked panels on one axis, split into three spectra.",
    "0005.png": "A negative-mode spectrum.",
    "0006.png": "A crowded spectrum: 59 peaks, many touching.",
}


def main() -> None:
    if "data" in SOURCE.parts:
        raise SystemExit("refusing to publish anything from data/")
    TARGET.mkdir(parents=True, exist_ok=True)
    figures = []
    for path in sorted(SOURCE.glob("*.png")):
        result = api.read_figure(path.read_bytes(), path.name)
        for spectrum in result["spectra"]:
            spectrum["formula"] = api.formula(spectrum) if spectrum["peaks"] else None
        result["note"] = NOTES.get(path.name, "")
        shutil.copyfile(path, TARGET / path.name)
        figures.append(result)
        print(f"{path.name}: {len(result['spectra'])} spectra, quality {result['quality']['score']}")
    (TARGET / "demo.json").write_text(json.dumps({"figures": figures}, default=_jsonable, separators=(",", ":")))
    print(f"wrote {TARGET / 'demo.json'}")


def _jsonable(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return str(value)


if __name__ == "__main__":
    main()
