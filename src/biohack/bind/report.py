"""Turning docking scores into `targets.csv` and the five pose files.

Two things happen here that a plain "sort by score" would get wrong.

**Size bias.** Vina's affinity grows with the number of heavy atoms, so the
biggest molecule in the set tends to win every pocket. We therefore score a
molecule for a target on how much it *prefers* that target as well as on how
hard it binds it, which is the quantity the question actually asks about.

**One binder each.** The brief says five molecules are hidden in the pile and
each binds one protein, so the rank-1 answers should be a one-to-one matching.
We solve for the best matching as a whole rather than letting one promiscuous
molecule take every first place — which is also the sanity check the task asks
for, enforced rather than merely tested.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")

from biohack.bind.engine import DockingResult
from biohack.bind.ligand import LigandFilter, pose_to_molblock, prepare_ligand
from biohack.bind.pockets import Pocket

MAX_GUESSES_PER_TARGET = 3
# Stand-in cost for a molecule/target pair that was never measured. Any real
# docking score is a small number of kcal/mol, so this loses to all of them
# while staying finite enough for the assignment to solve.
_UNMEASURED_COST = 1e6
"""Hard cap from the brief: a fourth row makes that target score zero."""


@dataclass(frozen=True)
class Molecule:
    """A distinct structure, and every spectrum that was identified as it."""

    smiles: str
    spectrum_ids: tuple[str, ...]

    @property
    def best_spectrum_id(self) -> str:
        return self.spectrum_ids[0]


@dataclass(frozen=True)
class Guess:
    """One row of `targets.csv`, with the numbers behind it."""

    target_id: int
    spectrum_id: str
    rank: int
    smiles: str
    affinity: float
    selectivity: float
    combined: float


def canonical_smiles(smiles: str) -> str:
    """RDKit's canonical form, or the input unchanged if it will not parse.

    An unparsable string is kept so the row still reaches the docking step,
    which reports the failure per molecule rather than dropping it silently.
    """
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else smiles


def read_structures(
    path: Path, catalogue: dict[str, str] | None = None
) -> list[Molecule]:
    """Group `structures.csv` into distinct molecules.

    Spectra sharing a structure are collapsed into one molecule, so it is
    docked once and the spare spectrum IDs become free lower-ranked guesses
    later.

    Args:
        path: the identification step's output.
        catalogue: InChIKey skeleton to SMILES, from `biohack.bind.catalogue`.
            The format allows a row to give only a key; without a structure
            there is nothing to dock, so we look it up locally rather than drop
            the row.
    """
    by_smiles: dict[str, list[str]] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("smiles") or "").strip()
            spectrum_id = (row.get("spectrum_id") or "").strip()
            if not smiles and catalogue:
                key = (row.get("inchikey14") or "").strip().split("-")[0].upper()
                smiles = catalogue.get(key, "")
            if not smiles or not spectrum_id:
                continue
            # Group on the canonical form, not the text. Two spellings of one
            # structure would otherwise be docked twice and could take rank 1
            # and rank 2 for the same target, spending a free guess on an
            # answer identical to the one above it. This is a live risk because
            # the SMILES can come either from the CSV or verbatim from the
            # reference library.
            smiles = canonical_smiles(smiles)
            ids = by_smiles.setdefault(smiles, [])
            if spectrum_id not in ids:
                ids.append(spectrum_id)
    return [
        Molecule(smiles=smiles, spectrum_ids=tuple(sorted(ids)))
        for smiles, ids in sorted(by_smiles.items())
    ]


def read_candidates(path: Path, limit: int | None = None) -> list[Molecule]:
    """Read `candidates.csv` as stand-in molecules, for testing the pipeline.

    Candidate IDs are used where spectrum IDs would go, so the output is
    obviously not a real submission.
    """
    molecules: list[Molecule] = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            molecules.append(
                Molecule(smiles=row["smiles"].strip(), spectrum_ids=(row["candidate_id"].strip(),))
            )
            if limit is not None and len(molecules) >= limit:
                break
    return molecules


def score_matrix(
    molecules: list[Molecule],
    results: dict[str, list[DockingResult]],
    target_ids: list[int],
    selectivity_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[Molecule]]:
    """Build the affinity, selectivity and combined-score matrices.

    Args:
        molecules: the distinct structures considered.
        results: docking results per SMILES, as returned by `dock_molecule`.
        target_ids: column order.
        selectivity_weight: how much a molecule's preference for one target
            counts relative to its raw affinity. 0 reproduces a plain sort by
            docking score.

    Returns:
        ``(affinity, selectivity, combined, docked)`` where each matrix is
        ``(n_docked, n_targets)`` and `docked` lists the molecules that have
        results, in row order. Lower is better in every matrix.
    """
    docked = [molecule for molecule in molecules if molecule.smiles in results]
    if not docked:
        empty = np.zeros((0, len(target_ids)))
        return empty, empty, empty, docked

    by_target = {target_id: column for column, target_id in enumerate(target_ids)}
    # NaN means "not docked here", which is different from "scored zero". Rows
    # start as NaN so a target with no result at all is also marked unmeasured
    # rather than silently scoring a perfect-looking 0.0.
    affinity = np.full((len(docked), len(target_ids)), np.nan)
    for row, molecule in enumerate(docked):
        for result in results[molecule.smiles]:
            if result.target_id in by_target:
                affinity[row, by_target[result.target_id]] = result.affinity

    # How much better than its own average this molecule does on this target,
    # averaging only over the targets it was actually docked into.
    with np.errstate(invalid="ignore"):
        means = np.nanmean(
            np.where(np.isfinite(affinity), affinity, np.nan), axis=1, keepdims=True
        )
    means = np.where(np.isfinite(means), means, 0.0)
    selectivity = affinity - means
    combined = affinity + selectivity_weight * selectivity

    # An unmeasured cell must never win. Pushing it to +inf keeps it out of both
    # the Hungarian assignment and the per-target sort without pretending to a
    # score.
    unmeasured = ~np.isfinite(affinity)
    selectivity = np.where(unmeasured, np.inf, selectivity)
    combined = np.where(unmeasured, np.inf, combined)
    return affinity, selectivity, combined, docked


def choose_guesses(
    docked: list[Molecule],
    affinity: np.ndarray,
    selectivity: np.ndarray,
    combined: np.ndarray,
    target_ids: list[int],
) -> list[Guess]:
    """Pick up to three spectrum IDs per target.

    Rank 1 comes from a one-to-one assignment over all targets at once, so no
    molecule can be the top answer twice. Ranks 2 and 3 prefer molecules that
    are not already another target's rank 1 — those are spoken for, and a wrong
    guess costs nothing, so the slots are better spent on fresh candidates — but
    they fall back to the assigned ones rather than leave a free slot empty.

    The exception is a molecule identified from several spectra: if we cannot
    tell which picture it came from, the alternatives are much stronger guesses
    than the next molecule down, and they take the free slots first.
    """
    if not docked:
        return []

    n_targets = len(target_ids)
    # The assignment cannot be handed infinities: a target no molecule could
    # be measured against is an all-infinite column, and SciPy rejects the
    # whole matrix as infeasible rather than leaving that target unassigned.
    # Losing every answer at ranking time, after hours of docking, is far
    # worse than guessing badly for one target -- and a wrong guess costs
    # nothing. So unmeasured cells become merely very expensive, and still
    # lose to anything real.
    feasible = np.where(np.isfinite(combined), combined, _UNMEASURED_COST)
    rows, columns = linear_sum_assignment(feasible)
    rank_one: dict[int, int] = {int(column): int(row) for row, column in zip(rows, columns)}
    assigned_rows = set(rank_one.values())

    guesses: list[Guess] = []
    for column, target_id in enumerate(target_ids):
        order: list[int] = []
        if column in rank_one:
            order.append(rank_one[column])
        ranked = [int(row) for row in np.argsort(combined[:, column])]
        order += [row for row in ranked if row not in order and row not in assigned_rows]
        order += [row for row in ranked if row not in order]

        rank = 1
        used: set[str] = set()
        for row in order:
            if rank > MAX_GUESSES_PER_TARGET:
                break
            molecule = docked[row]
            # Spend the free slots on this molecule's other spectra first.
            for spectrum_id in molecule.spectrum_ids:
                if rank > MAX_GUESSES_PER_TARGET:
                    break
                if spectrum_id in used:
                    continue  # one spectrum can be named under two structures
                used.add(spectrum_id)
                guesses.append(
                    Guess(
                        target_id=target_id,
                        spectrum_id=spectrum_id,
                        rank=rank,
                        smiles=molecule.smiles,
                        affinity=float(affinity[row, column]),
                        selectivity=float(selectivity[row, column]),
                        combined=float(combined[row, column]),
                    )
                )
                rank += 1
    return guesses


def write_targets_csv(path: Path, guesses: list[Guess]) -> None:
    """Write `targets.csv`, refusing to emit more than three rows per target."""
    counts: dict[int, int] = {}
    for guess in guesses:
        counts[guess.target_id] = counts.get(guess.target_id, 0) + 1
    over = {target: count for target, count in counts.items() if count > MAX_GUESSES_PER_TARGET}
    if over:
        raise ValueError(f"too many guesses, those targets would score zero: {over}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["target_id", "spectrum_id", "rank"])
        for guess in sorted(guesses, key=lambda g: (g.target_id, g.rank)):
            writer.writerow([guess.target_id, guess.spectrum_id, guess.rank])


@dataclass(frozen=True)
class PoseCheck:
    """Whether a written pose is usable: right frame, inside the stated box."""

    target_id: int
    spectrum_id: str
    atoms_in_box: int
    n_atoms: int
    centroid: tuple[float, float, float]

    @property
    def ok(self) -> bool:
        return self.atoms_in_box == self.n_atoms

    def describe(self) -> str:
        where = "inside the box" if self.ok else "OUTSIDE THE BOX"
        return (
            f"target {self.target_id} ({self.spectrum_id}): "
            f"{self.atoms_in_box}/{self.n_atoms} atoms {where}, "
            f"centroid ({self.centroid[0]:.1f}, {self.centroid[1]:.1f}, {self.centroid[2]:.1f})"
        )


def write_pose(
    path: Path,
    guess: Guess,
    result: DockingResult,
    pocket: Pocket,
    n_conformers: int,
    limits: LigandFilter | None = None,
    tolerance: float = 0.0,
) -> PoseCheck:
    """Write one `poses/target_<n>.sdf` and verify it sits in the box.

    The conformer is rebuilt from the SMILES with the same seed the docking
    used, so the atom order and the stored pose line up. Coordinates are
    absolute positions in the PDB's frame: a pose written in any other frame
    scores nothing, hence the check we return.
    """
    # The same settings the docking used, so the conformer this pose refers to
    # is regenerated identically and the atom order lines up.
    ligand = prepare_ligand(guess.smiles, n_conformers=n_conformers, limits=limits)
    block = pose_to_molblock(
        ligand,
        result.conformer_index,
        result.coords,
        name=f"target_{guess.target_id}_{guess.spectrum_id}",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(block + "$$$$\n")

    inside = pocket.contains(result.coords, tolerance=tolerance)
    centroid = result.coords.mean(axis=0)
    return PoseCheck(
        target_id=guess.target_id,
        spectrum_id=guess.spectrum_id,
        atoms_in_box=int(inside.sum()),
        n_atoms=int(len(inside)),
        centroid=(float(centroid[0]), float(centroid[1]), float(centroid[2])),
    )


def sanity_check(guesses: list[Guess], target_ids: list[int]) -> list[str]:
    """Warnings worth printing before anyone trusts the answers."""
    warnings: list[str] = []

    rank_one = {g.target_id: g.smiles for g in guesses if g.rank == 1}
    missing = [t for t in target_ids if t not in rank_one]
    if missing:
        warnings.append(f"no rank-1 guess for target(s) {missing}")
    if len(set(rank_one.values())) == 1 and len(rank_one) > 1:
        warnings.append(
            "every target picked the same molecule: the scoring is wrong, not the biology"
        )

    for target_id in target_ids:
        for_target = [g for g in guesses if g.target_id == target_id]
        if len(for_target) > MAX_GUESSES_PER_TARGET:
            warnings.append(f"target {target_id} has {len(for_target)} guesses and will score zero")
        elif len(for_target) < MAX_GUESSES_PER_TARGET:
            warnings.append(
                f"target {target_id} has only {len(for_target)} guesses; "
                "the spare slots are free, so this is wasted"
            )

    top = [g for g in guesses if g.rank == 1]
    if top and all(g.affinity > -5.0 for g in top):
        warnings.append(
            "no rank-1 guess scores better than -5 kcal/mol; the identified set "
            "may not contain the real binders"
        )
    return warnings
