"""`biohack-bind`: dock the identified molecules and answer `targets.csv`.

    biohack-bind prepare                 # parse the receptors, build the grids
    biohack-bind run                     # the full pipeline, writes submission files
    biohack-bind run --candidates 200    # same, on candidate structures, for testing
    biohack-bind redock                  # validate against the bound cofactors

All options go after the subcommand.

The run is resumable: every molecule's result is cached under `cache/bind/`, so
re-running after an interruption only docks what is left.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tqdm import tqdm

from biohack.bind.engine import (
    DockingConfig,
    DockingResult,
    LigandError,
    dock_molecule,
    get_grids,
    load_targets,
)
import numpy as np

from biohack.bind.catalogue import build_catalogue
from biohack.bind.ligand import LigandFilter
from biohack.bind.pockets import read_pockets
from biohack.bind.report import (
    Molecule,
    choose_guesses,
    read_candidates,
    read_structures,
    sanity_check,
    score_matrix,
    write_pose,
    write_targets_csv,
)
from biohack.bind.search import SearchSettings
from biohack.bind.validate import redock_cofactor

# Set once per worker process so the grids are loaded from cache a single time
# rather than for every molecule.
_WORKER_STATE: dict[str, object] = {}


def _worker_init(config: DockingConfig, target_ids: list[int]) -> None:
    _WORKER_STATE["config"] = config
    _WORKER_STATE["grids"] = {
        target_id: get_grids(config, target_id) for target_id in target_ids
    }


def _worker_dock(smiles: str) -> tuple[str, list[DockingResult] | None, str | None]:
    config = _WORKER_STATE["config"]
    grids = _WORKER_STATE["grids"]
    try:
        return smiles, dock_molecule(smiles, config, grids), None  # type: ignore[arg-type]
    except LigandError as error:
        return smiles, None, str(error)
    except Exception as error:  # pragma: no cover - one bad molecule must not stop the run
        return smiles, None, f"{type(error).__name__}: {error}"


def dock_all(
    molecules: list[Molecule], config: DockingConfig, target_ids: list[int], jobs: int
) -> tuple[dict[str, list[DockingResult]], dict[str, str]]:
    """Dock every molecule into every target, in parallel, with progress.

    Returns:
        ``(results, skipped)``: docking results by SMILES, and the reason each
        skipped molecule was skipped.
    """
    results: dict[str, list[DockingResult]] = {}
    skipped: dict[str, str] = {}
    smiles_list = [molecule.smiles for molecule in molecules]

    if jobs == 1:
        _worker_init(config, target_ids)
        iterator = (_worker_dock(smiles) for smiles in smiles_list)
        for smiles, docked, error in tqdm(iterator, total=len(smiles_list), desc="docking"):
            (skipped if docked is None else results)[smiles] = error or docked  # type: ignore[assignment]
        return results, skipped

    with ProcessPoolExecutor(
        max_workers=jobs, initializer=_worker_init, initargs=(config, target_ids)
    ) as pool:
        for smiles, docked, error in tqdm(
            pool.map(_worker_dock, smiles_list, chunksize=1),
            total=len(smiles_list),
            desc="docking",
        ):
            if docked is None:
                skipped[smiles] = error or "unknown failure"
            else:
                results[smiles] = docked
    return results, skipped


def _target_ids(args: argparse.Namespace, available: list[int]) -> list[int]:
    """Validated, de-duplicated, ordered target ids.

    A repeated id would add a second column for the same target, which then
    skews every molecule's mean and produces six rows for that target -- a
    failure that otherwise surfaces only after the whole docking run.
    """
    unknown = sorted(set(args.targets) - set(available))
    if unknown:
        raise SystemExit(
            f"no such target(s): {unknown}. Available: {sorted(available)}"
        )
    return sorted(set(args.targets))


def _config_from_args(args: argparse.Namespace) -> DockingConfig:
    return DockingConfig(
        proteins_dir=args.proteins,
        cache_dir=args.cache,
        grid_spacing=args.spacing,
        n_conformers=args.conformers,
        keep_waters=args.keep_waters,
        search=SearchSettings(
            n_steps=args.steps,
            steps_per_heavy_atom=args.steps_per_heavy_atom,
            n_refine=args.refine,
            soft_repulsion=args.soft_repulsion,
            seed=args.seed,
        ),
        limits=LigandFilter(
            max_molecular_weight=args.max_weight, max_heavy_atoms=args.max_heavy_atoms
        ),
    )


def command_prepare(args: argparse.Namespace) -> int:
    """Parse the receptors and build (or rebuild) their grid maps."""
    config = _config_from_args(args)
    receptors, pockets = load_targets(config)
    for target_id in _target_ids(args, sorted(pockets)):
        receptor = receptors[target_id]
        pocket = pockets[target_id]
        kept = ", ".join(f"{name}x{count}" for name, count in sorted(receptor.kept_hetero.items()))
        dropped = ", ".join(
            f"{name}x{count}" for name, count in sorted(receptor.dropped_hetero.items())
        )
        print(
            f"target {target_id}: {len(receptor)} atoms "
            f"({receptor.n_protein_atoms} protein)\n"
            f"  kept hetero:    {kept or 'none'}\n"
            f"  dropped as solvent: {dropped or 'none'}\n"
            f"  box centre {pocket.centre.round(2).tolist()} size {pocket.size.tolist()}"
        )
        grids = get_grids(config, target_id, rebuild=args.rebuild_grids)
        print(f"  grid {grids.shape} at {grids.spacing} A, {len(grids.type_index)} atom types")
    return 0


def _load_molecules(args: argparse.Namespace) -> list[Molecule]:
    if args.candidates is not None:
        path = args.candidates_file
        molecules = read_candidates(path, limit=args.candidates or None)
        print(f"loaded {len(molecules)} test molecules from {path}", file=sys.stderr)
        return molecules
    catalogue = build_catalogue(
        candidates=args.candidates_file, library=args.library_file
    )
    molecules = read_structures(args.structures, catalogue=catalogue)
    print(
        f"loaded {len(molecules)} distinct structures from {args.structures} "
        f"({len(catalogue)} local structures available to resolve bare InChIKeys)",
        file=sys.stderr,
    )
    return molecules


def command_run(args: argparse.Namespace) -> int:
    """The whole thing: prepare, dock, rank, write `targets.csv` and the poses."""
    config = _config_from_args(args)
    pockets = read_pockets(config.proteins_dir / "pockets.csv")
    target_ids = _target_ids(args, sorted(pockets))

    molecules = _load_molecules(args)
    if not molecules:
        print(
            "No molecules to dock. structures.csv is empty, so there is nothing to "
            "rank yet; pass --candidates N to exercise the pipeline meanwhile.",
            file=sys.stderr,
        )
        return 1

    print("building grid maps (cached after the first run)", file=sys.stderr)
    for target_id in target_ids:
        get_grids(config, target_id, rebuild=args.rebuild_grids)

    results, skipped = dock_all(molecules, config, target_ids, jobs=args.jobs)
    print(f"docked {len(results)} molecules, skipped {len(skipped)}", file=sys.stderr)
    for smiles, reason in list(skipped.items())[:10]:
        print(f"  skipped {smiles[:60]}: {reason}", file=sys.stderr)
    if len(skipped) > 10:
        print(f"  ... and {len(skipped) - 10} more", file=sys.stderr)

    affinity, selectivity, combined, docked = score_matrix(
        molecules, results, target_ids, selectivity_weight=args.selectivity_weight
    )
    guesses = choose_guesses(docked, affinity, selectivity, combined, target_ids)

    write_targets_csv(args.out_targets, guesses)
    print(f"\nwrote {args.out_targets}")
    print(f"{'target':>6} {'rank':>4}  {'spectrum':<12} {'affinity':>9} {'selectivity':>11}")
    for guess in sorted(guesses, key=lambda g: (g.target_id, g.rank)):
        print(
            f"{guess.target_id:>6} {guess.rank:>4}  {guess.spectrum_id:<12} "
            f"{guess.affinity:>9.2f} {guess.selectivity:>11.2f}"
        )

    bad_poses = 0
    if not args.no_poses:
        print()
        by_smiles_target = {
            (smiles, result.target_id): result
            for smiles, docked_results in results.items()
            for result in docked_results
        }
        for guess in guesses:
            if guess.rank != 1:
                continue
            result = by_smiles_target[(guess.smiles, guess.target_id)]
            if not np.all(np.isfinite(result.coords)):
                # This molecule was never docked into this box, so there is no
                # pose to write. Writing one anyway would put a file of
                # placeholder coordinates into the submission.
                print(
                    f"pose: target {guess.target_id} ({guess.spectrum_id}): not docked "
                    "into this box, so no pose was written",
                    file=sys.stderr,
                )
                bad_poses += 1
                continue
            check = write_pose(
                args.poses_dir / f"target_{guess.target_id}.sdf",
                guess,
                result,
                pockets[guess.target_id],
                n_conformers=config.n_conformers,
                limits=config.limits,
            )
            print(f"pose: {check.describe()}")
            if not check.ok:
                print(
                    "  ^ this pose is outside the box it was docked into and would "
                    "score nothing; it has been written but should not be submitted",
                    file=sys.stderr,
                )
                bad_poses += 1

    warnings = sanity_check(guesses, target_ids)
    if warnings:
        print("\nsanity checks:", file=sys.stderr)
        for warning in warnings:
            print(f"  ! {warning}", file=sys.stderr)
    # A non-zero exit so a scripted run cannot quietly ship an unusable pose.
    return 2 if bad_poses else 0


def command_redock(args: argparse.Namespace) -> int:
    """Redock a bound cofactor into its own site and report the RMSD.

    This is the only ground truth we have locally, so it is how we know the
    poses we submit are worth submitting. Rigid mode checks the scoring and the
    search; full mode checks the whole pipeline, conformer generation included.
    """
    config = _config_from_args(args)
    failures = 0
    for target_id, residue in args.cofactors:
        for mode in args.modes:
            result = redock_cofactor(
                config.proteins_dir / f"target_{target_id}.pdb",
                target_id,
                residue,
                mode=mode,
                n_conformers=config.n_conformers,
                search=config.search,
                grid_spacing=config.grid_spacing,
            )
            print(result.describe())
            if mode == "rigid" and not (result.rmsd <= 2.0):
                failures += 1
    if failures:
        print(
            f"\n{failures} rigid redocking(s) missed by more than 2 A: the scoring "
            "function or the search is wrong, not the chemistry",
            file=sys.stderr,
        )
    return 1 if failures else 0


def _cofactor(text: str) -> tuple[int, str]:
    """Parse a `target:residue` pair, for example `1:NDP`."""
    target_id, _, residue = text.partition(":")
    if not residue:
        raise argparse.ArgumentTypeError(f"expected target:residue, got {text!r}")
    return int(target_id), residue.upper()


def build_parser() -> argparse.ArgumentParser:
    # Settings shared by every subcommand live on a parent parser, which is
    # attached to the subparsers ONLY. Attaching it to the top-level parser as
    # well looks harmless and is not: argparse fills the subcommand's namespace
    # with that parser's defaults and copies them over whatever the top-level
    # parser already set, so `--spacing 0.8 run` would silently run at the
    # default 0.8 -> 0.4 and, worse, compute the default cache fingerprint. All
    # of these go after the subcommand.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--proteins", type=Path, default=Path("data/proteins"), help="directory of target PDBs"
    )
    common.add_argument("--cache", type=Path, default=Path("cache/bind"), help="cache directory")
    common.add_argument(
        "--targets",
        type=int,
        nargs="+",
        default=[1, 2, 3, 4, 5],
        help="which targets to work on",
    )
    common.add_argument("--spacing", type=float, default=0.4, help="grid spacing in angstrom")
    common.add_argument(
        "--conformers", type=int, default=16, help="conformers generated per molecule"
    )
    common.add_argument(
        "--steps", type=int, default=24, help="Monte Carlo steps per conformer"
    )
    common.add_argument(
        "--steps-per-heavy-atom",
        type=float,
        default=SearchSettings.steps_per_heavy_atom,
        help="step budget per heavy atom; the real budget is the larger of this and --steps",
    )
    common.add_argument(
        "--refine",
        type=int,
        default=SearchSettings.n_refine,
        help="rigid placements carried into the flexible stage (0 skips it)",
    )
    common.add_argument(
        "--soft-repulsion",
        type=float,
        default=SearchSettings.soft_repulsion,
        help="steric wall weight during placement; 1.0 disables the softening",
    )
    common.add_argument("--seed", type=int, default=20261129, help="random seed")
    common.add_argument(
        "--keep-waters", action="store_true", help="keep crystallographic waters in the receptor"
    )
    common.add_argument(
        "--rebuild-grids", action="store_true", help="recompute the grid maps even if cached"
    )
    common.add_argument("--max-weight", type=float, default=900.0, help="molecular weight cap")
    common.add_argument("--max-heavy-atoms", type=int, default=70, help="heavy atom cap")

    parser = argparse.ArgumentParser(
        prog="biohack-bind",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", parents=[common], help="parse receptors and build grid maps"
    )
    prepare.set_defaults(handler=command_prepare)

    run = subparsers.add_parser(
        "run", parents=[common], help="dock, rank and write the submission files"
    )
    run.add_argument(
        "--structures",
        type=Path,
        default=Path("submission_files/structures.csv"),
        help="identified molecule per spectrum",
    )
    run.add_argument(
        "--candidates",
        type=int,
        nargs="?",
        const=0,
        default=None,
        metavar="N",
        help="test mode: dock N molecules from candidates.csv instead (0 for all)",
    )
    run.add_argument(
        "--candidates-file",
        type=Path,
        default=Path("data/candidates/candidates.csv"),
        help="candidate structures used by --candidates",
    )
    run.add_argument(
        "--library-file",
        type=Path,
        default=Path("data/ms_database/library.mgf"),
        help="reference library, used to turn a bare InChIKey into a structure",
    )
    run.add_argument(
        "--out-targets",
        type=Path,
        default=Path("submission_files/targets.csv"),
        help="where to write the answers",
    )
    run.add_argument(
        "--poses-dir",
        type=Path,
        default=Path("submission_files/poses"),
        help="where to write the rank-1 poses",
    )
    run.add_argument("--no-poses", action="store_true", help="skip writing SDF poses")
    run.add_argument(
        "--selectivity-weight",
        type=float,
        default=1.0,
        help="weight on a molecule's preference for a target; 0 sorts by raw score",
    )
    run.add_argument("--jobs", type=int, default=0, help="worker processes; 0 picks a sensible default")
    run.set_defaults(handler=command_run)

    redock = subparsers.add_parser(
        "redock",
        parents=[common],
        help="validate the engine by redocking a cofactor into its own site",
    )
    redock.add_argument(
        "--cofactors",
        type=_cofactor,
        nargs="+",
        default=[(1, "NDP"), (2, "HH2")],
        metavar="TARGET:RESIDUE",
        help="which bound hetero groups to redock",
    )
    redock.add_argument(
        "--modes",
        nargs="+",
        choices=["rigid", "full"],
        default=["rigid", "full"],
        help="rigid tests the search, full tests the whole pipeline",
    )
    redock.set_defaults(handler=command_redock)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "jobs", 1) == 0:
        import os

        args.jobs = max(1, (os.cpu_count() or 2) - 1)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
