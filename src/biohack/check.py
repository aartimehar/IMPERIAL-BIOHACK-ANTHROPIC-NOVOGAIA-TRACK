"""Check the submission files against the formats the brief specifies.

The answers are scored by someone else's code, so a file that is right in
substance but wrong in shape scores nothing. This checks the shape: column
names, identifier conventions, cross-references between files, and the two
rules that silently zero a score if broken -- more than three guesses for a
target, and a pose written in the wrong coordinate frame.

    uv run biohack-check

It exits non-zero if anything fails, so it can gate a submission.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

# At most this many guesses per protein; a fourth scores that target zero.
MAX_GUESSES_PER_TARGET = 3
TARGET_IDS = (1, 2, 3, 4, 5)
SPECTRUM_ID = re.compile(r"\d{4}[a-z]?")


@dataclass
class Report:
    """Pass/fail lines, in the order they were checked."""

    lines: list[str] = field(default_factory=list)
    failures: int = 0

    def check(self, passed: bool, label: str, detail: str = "") -> bool:
        # `detail` explains a failure, so showing it beside PASS reads as a
        # warning about something that is in fact fine.
        suffix = f" - {detail}" if detail and not passed else ""
        self.lines.append(f"{'PASS' if passed else 'FAIL'}  {label}{suffix}")
        self.failures += not passed
        return passed

    def note(self, text: str) -> None:
        self.lines.append(f"      {text}")


def check_spectra(path: Path, report: Report) -> list[str]:
    """Check spectra.mgf and return the spectrum IDs it defines."""
    if not report.check(path.exists(), f"{path} exists"):
        return []
    text = path.read_text()

    report.check(
        text.count("BEGIN IONS") == text.count("END IONS"),
        "every BEGIN IONS has an END IONS",
    )

    ids: list[str] = []
    missing_title = malformed_peaks = 0
    for block in text.split("BEGIN IONS")[1:]:
        body = block.split("END IONS")[0]
        title = re.search(r"^TITLE=(\S+)", body, re.M)
        if title is None:
            missing_title += 1
            continue
        ids.append(title.group(1))
        for line in body.splitlines():
            line = line.strip()
            if not line or not line[0].isdigit():
                continue  # a header field, not a peak
            parts = line.split()
            if len(parts) != 2 or not _both_numbers(parts):
                malformed_peaks += 1

    report.check(missing_title == 0, "every block has a TITLE", f"{missing_title} without one")
    report.check(malformed_peaks == 0, "every peak line is 'm/z intensity'", f"{malformed_peaks} malformed")
    report.check(len(ids) == len(set(ids)), "spectrum IDs are unique", f"{len(ids) - len(set(ids))} repeated")

    odd = [i for i in ids if not SPECTRUM_ID.fullmatch(i)]
    report.check(not odd, "IDs look like 0578 or 0578a", f"{len(odd)}: {odd[:3]}")

    # A stacked image contributes 0578a, 0578b, ... with no letter skipped.
    panels: dict[str, list[str]] = defaultdict(list)
    for spectrum_id in ids:
        if spectrum_id[-1].isalpha():
            panels[spectrum_id[:-1]].append(spectrum_id[-1])
    broken = [
        stem
        for stem, letters in panels.items()
        if sorted(letters) != [chr(ord("a") + n) for n in range(len(letters))]
    ]
    report.check(not broken, "stacked panels lettered from 'a' with none skipped", f"{len(broken)}: {broken[:3]}")
    report.note(f"{len(ids)} spectra, {sum(1 for i in ids if i[-1].isalpha())} of them stacked panels")
    return ids


def _both_numbers(parts: list[str]) -> bool:
    try:
        float(parts[0]), float(parts[1])
    except ValueError:
        return False
    return True


def check_structures(path: Path, spectrum_ids: list[str], report: Report) -> None:
    """Check structures.csv: columns, references, and that the SMILES parse."""
    if not report.check(path.exists(), f"{path} exists"):
        return
    rows = list(csv.DictReader(path.open()))
    if not report.check(bool(rows), "structures.csv has rows"):
        return

    report.check(
        list(rows[0].keys()) == ["spectrum_id", "smiles", "inchikey14"],
        "columns are exactly spectrum_id, smiles, inchikey14",
        str(list(rows[0].keys())),
    )
    unknown = {r["spectrum_id"] for r in rows} - set(spectrum_ids)
    report.check(not unknown, "every row refers to a spectrum in spectra.mgf", f"{len(unknown)}: {sorted(unknown)[:3]}")

    bad_keys = [r["spectrum_id"] for r in rows if r["inchikey14"] and len(r["inchikey14"]) != 14]
    report.check(not bad_keys, "every inchikey14 is 14 characters", f"{len(bad_keys)}")

    unparsable = _unparsable_smiles(rows)
    if unparsable is not None:
        report.check(not unparsable, "every SMILES parses", f"{len(unparsable)}: {unparsable[:3]}")

    named = sum(1 for r in rows if r["smiles"] or r["inchikey14"])
    report.note(f"{len(rows)} rows, {named} named, {len(rows) - named} left blank")


def _unparsable_smiles(rows: list[dict]) -> list[str] | None:
    """Spectrum IDs whose SMILES RDKit rejects, or None if RDKit is absent."""
    try:
        from rdkit import Chem, RDLogger
    except ImportError:
        return None
    RDLogger.DisableLog("rdApp.*")
    return [r["spectrum_id"] for r in rows if r["smiles"] and Chem.MolFromSmiles(r["smiles"]) is None]


def check_targets(path: Path, spectrum_ids: list[str], report: Report) -> dict[int, str]:
    """Check targets.csv and return each target's rank-1 spectrum."""
    if not report.check(path.exists(), f"{path} exists"):
        return {}
    rows = list(csv.DictReader(path.open()))
    if not rows:
        report.check(False, "targets.csv has rows", "empty: this part of the submission scores zero")
        return {}

    report.check(
        list(rows[0].keys()) == ["target_id", "spectrum_id", "rank"],
        "columns are exactly target_id, spectrum_id, rank",
        str(list(rows[0].keys())),
    )

    by_target: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        by_target[int(row["target_id"])].append(row)

    over = {t: len(rs) for t, rs in by_target.items() if len(rs) > MAX_GUESSES_PER_TARGET}
    report.check(not over, f"at most {MAX_GUESSES_PER_TARGET} guesses per target", f"over: {over}")

    unknown = {r["spectrum_id"] for r in rows} - set(spectrum_ids)
    report.check(not unknown, "every guess names a spectrum in spectra.mgf", f"{sorted(unknown)[:3]}")

    missing = [t for t in TARGET_IDS if t not in by_target]
    report.check(not missing, "all five targets answered", f"missing {missing}")

    bad_ranks = {
        t: sorted(int(r["rank"]) for r in rs)
        for t, rs in by_target.items()
        if sorted(int(r["rank"]) for r in rs) != list(range(1, len(rs) + 1))
    }
    report.check(not bad_ranks, "ranks run 1, 2, 3 within each target", str(bad_ranks))

    firsts = {t: next((r["spectrum_id"] for r in rs if r["rank"] == "1"), "") for t, rs in by_target.items()}
    distinct = len({s for s in firsts.values() if s})
    report.check(
        distinct == len([s for s in firsts.values() if s]),
        "the five rank-1 answers are five different spectra",
        f"only {distinct} distinct: one molecule winning every target means the scoring is wrong",
    )
    report.note(f"rank-1 answers: {firsts}")
    return firsts


def check_poses(poses_dir: Path, pockets_path: Path, firsts: dict[int, str], report: Report) -> None:
    """Check each pose exists and sits inside its target's stated box."""
    boxes = _read_pockets(pockets_path)
    for target_id in TARGET_IDS:
        path = poses_dir / f"target_{target_id}.sdf"
        if not path.exists():
            report.note(f"no pose for target {target_id} (optional, worth up to its share of 5%)")
            continue
        coordinates = _read_sdf_coordinates(path)
        if not report.check(bool(coordinates), f"target_{target_id}.sdf has atoms"):
            continue
        box = boxes.get(target_id)
        if box is None:
            continue
        centre, size = box
        outside = [
            point
            for point in coordinates
            if any(abs(point[axis] - centre[axis]) > size[axis] / 2 + 1e-6 for axis in range(3))
        ]
        report.check(
            not outside,
            f"target_{target_id} pose sits inside the stated box",
            f"{len(outside)}/{len(coordinates)} atoms outside: the frame is probably wrong",
        )


def _read_pockets(path: Path) -> dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    if not path.exists():
        return {}
    boxes = {}
    for row in csv.DictReader(path.open()):
        boxes[int(row["target_id"])] = (
            (float(row["centre_x"]), float(row["centre_y"]), float(row["centre_z"])),
            (float(row["size_x"]), float(row["size_y"]), float(row["size_z"])),
        )
    return boxes


def _read_sdf_coordinates(path: Path) -> list[tuple[float, float, float]]:
    """Atom coordinates from the first molecule of an SDF, without RDKit."""
    lines = path.read_text().splitlines()
    if len(lines) < 4:
        return []
    try:
        n_atoms = int(lines[3][:3])
    except ValueError:
        return []
    points = []
    for line in lines[4 : 4 + n_atoms]:
        try:
            points.append((float(line[0:10]), float(line[10:20]), float(line[20:30])))
        except ValueError:
            return points
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--submission", type=Path, default=Path("submission_files"))
    parser.add_argument("--proteins", type=Path, default=Path("data/proteins"))
    arguments = parser.parse_args()

    report = Report()
    spectrum_ids = check_spectra(arguments.submission / "spectra.mgf", report)
    check_structures(arguments.submission / "structures.csv", spectrum_ids, report)
    firsts = check_targets(arguments.submission / "targets.csv", spectrum_ids, report)
    check_poses(arguments.submission / "poses", arguments.proteins / "pockets.csv", firsts, report)

    print("\n".join(report.lines))
    if report.failures:
        print(f"\n{report.failures} check(s) failed")
        sys.exit(1)
    print("\nall checks passed")


if __name__ == "__main__":
    main()
