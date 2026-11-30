"""Dock every guess in `targets.csv` and write its pose, for the viewer.

    uv run python -m biohack.web.poses            # all guesses, all targets
    uv run python -m biohack.web.poses --jobs 4

The submission keeps only the rank-1 pose per protein (`poses/target_<n>.sdf`).
To show all three guesses docked, this re-docks each guessed molecule with
exactly the settings `biohack-bind run` uses (its own argument parser builds
the config), so a rank-1 pose here matches the submitted one. Results share
`biohack-bind`'s cache under `cache/bind/`, so molecules it has already docked
on this machine are not docked again.

Poses go to `outputs/poses/target_<n>_rank<k>.sdf`, which is git-ignored: they
are derived results for display, not part of the submission.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

OUT_DIR = Path("outputs/poses")


def guesses(targets_csv: Path) -> list[dict[str, str]]:
    with targets_csv.open(newline="", encoding="utf-8") as handle:
        return [row for row in csv.DictReader(handle) if row.get("spectrum_id")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--targets", type=Path, default=Path("submission_files/targets.csv"))
    parser.add_argument("--structures", type=Path, default=Path("submission_files/structures.csv"))
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    arguments = parser.parse_args()

    # Imported here so `--help` works without RDKit.
    from biohack.bind.cli import _config_from_args, build_parser, dock_all
    from biohack.bind.ligand import pose_to_molblock, prepare_ligand
    from biohack.bind.report import Molecule, read_structures

    bind_args = build_parser().parse_args(["run"])
    config = _config_from_args(bind_args)
    target_ids = list(bind_args.targets)

    smiles_of = {
        spectrum_id: molecule.smiles
        for molecule in read_structures(arguments.structures)
        for spectrum_id in molecule.spectrum_ids
    }
    rows = guesses(arguments.targets)
    wanted = sorted({smiles_of[r["spectrum_id"]] for r in rows if r["spectrum_id"] in smiles_of})
    print(f"{len(rows)} guesses, {len(wanted)} distinct molecules to dock", flush=True)

    molecules = [Molecule(smiles=s, spectrum_ids=()) for s in wanted]
    results, skipped = dock_all(molecules, config, target_ids, jobs=min(arguments.jobs, len(molecules)))
    for smiles, reason in skipped.items():
        print(f"  skipped {smiles[:60]}: {reason}")

    arguments.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for row in rows:
        target_id, rank, spectrum_id = int(row["target_id"]), int(row["rank"]), row["spectrum_id"]
        smiles = smiles_of.get(spectrum_id)
        docked = {r.target_id: r for r in results.get(smiles, [])} if smiles else {}
        result = docked.get(target_id)
        entry = {"target_id": target_id, "rank": rank, "spectrum_id": spectrum_id, "smiles": smiles or ""}
        if result is None or not all(map(lambda v: v == v, result.coords.ravel())):
            entry["error"] = "not docked into this box"
            summary.append(entry)
            continue
        ligand = prepare_ligand(smiles, n_conformers=config.n_conformers, limits=config.limits)
        block = pose_to_molblock(
            ligand, result.conformer_index, result.coords, name=f"target_{target_id}_rank{rank}_{spectrum_id}"
        )
        properties = (
            f">  <spectrum_id>\n{spectrum_id}\n\n>  <rank>\n{rank}\n\n"
            f">  <affinity_kcal_mol>\n{result.affinity:.3f}\n\n"
        )
        path = arguments.out / f"target_{target_id}_rank{rank}.sdf"
        path.write_text(block + properties + "$$$$\n", encoding="utf-8")
        entry["affinity"] = round(float(result.affinity), 3)
        entry["file"] = str(path)
        summary.append(entry)
        print(f"target {target_id} rank {rank} {spectrum_id:<6} {result.affinity:7.2f} kcal/mol -> {path}")

    (arguments.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {sum('file' in e for e in summary)} poses to {arguments.out}")


if __name__ == "__main__":
    main()
