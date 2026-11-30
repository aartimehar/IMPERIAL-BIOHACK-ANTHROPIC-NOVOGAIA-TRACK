"""Identify spectra whose compound has no reference spectrum.

Some answers are only in `data/candidates/candidates.csv`: 1,500 structures
with no spectra at all, so there is nothing to compare a query against.
Instead the fragments each structure *could* produce are predicted and
compared with the peaks that were actually observed.

The prediction is deliberately crude. Breaking one or two single bonds
reproduces most of what collision-induced dissociation does to a small
molecule, and hydrogen atoms are allowed to move across a break because
they routinely do. What this cannot do is predict intensities or
rearrangements, so the score says "these peaks are consistent with this
structure", not "this structure would give this spectrum".
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

PROTON_MASS = 1.007276
HYDROGEN_MASS = 1.007825
ELECTRON_MASS = 0.000549

# Adducts worth considering, as (name, mass added to the neutral, positive).
ADDUCTS: tuple[tuple[str, float, bool], ...] = (
    ("[M+H]+", PROTON_MASS, True),
    ("[M+Na]+", 22.989218, True),
    ("[M+NH4]+", 18.033823, True),
    ("[M+K]+", 38.963158, True),
    ("[M-H]-", -PROTON_MASS, False),
    ("[M+Cl]-", 34.969402, False),
    ("[M+HCOO]-", 44.998201, False),
    ("[M]+", -ELECTRON_MASS, True),
)
# How far a fragment may sit from a peak and still explain it.
FRAGMENT_TOLERANCE = 0.4  # Da
# Hydrogen transfers allowed across a broken bond.
HYDROGEN_SHIFTS = (-2, -1, 0, 1, 2)
MAX_BONDS_TO_BREAK = 2
# Structures with more rotatable-ish bonds than this are only broken once;
# trying every pair would take far longer than it is worth.
PAIR_BREAK_BOND_LIMIT = 40


@dataclass(frozen=True)
class Candidate:
    """One structure from the candidate list."""

    candidate_id: str
    smiles: str
    mass: float  # monoisotopic mass of the neutral molecule
    inchikey14: str
    formula: str = ""  # molecular formula of the neutral molecule


def load_candidates(path: str | Path = "data/candidates/candidates.csv") -> list[Candidate]:
    """Read the candidate structures and compute each one's exact mass."""
    candidates = []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            molecule = Chem.MolFromSmiles(row["smiles"])
            if molecule is None:
                continue
            key = Chem.MolToInchiKey(molecule)
            candidates.append(
                Candidate(
                    candidate_id=row["candidate_id"],
                    smiles=row["smiles"],
                    mass=float(ExactMolWt(molecule)),
                    inchikey14=key.split("-")[0] if key else "",
                    formula=_normalise_formula(CalcMolFormula(molecule)),
                )
            )
    return candidates


def _normalise_formula(formula: str) -> str:
    """Strip a trailing charge mark so formulas compare equal.

    RDKit writes a charged species as "C23H24O2P+" and a figure may print
    either form; only the charge is removed, never an element count.
    """
    return re.sub(r"\d*[+-]+$", "", formula.strip()) if formula else ""


@lru_cache(maxsize=200_000)
def formula_matches(printed: str, candidate_formula: str) -> bool:
    """True when a figure's printed formula agrees with a candidate's.

    The figure prints the formula of the ion or the neutral more or less
    interchangeably, so a difference of one hydrogen is not a disagreement.
    """
    printed, candidate_formula = _normalise_formula(printed), candidate_formula
    if not printed or not candidate_formula:
        return True  # nothing printed, so nothing to contradict
    if printed == candidate_formula:
        return True
    printed_counts = _element_counts(printed)
    candidate_counts = _element_counts(candidate_formula)
    # One hydrogen either way is the ion-versus-neutral ambiguity. More than
    # that is a different molecule: comparing with hydrogen ignored entirely
    # would match a formula fifty-seven hydrogens away.
    if printed_counts.pop("H", 0) - candidate_counts.pop("H", 0) not in (-1, 0, 1):
        return False
    return printed_counts == candidate_counts


def _element_counts(formula: str) -> dict[str, int]:
    """Element counts of a formula, as a dictionary."""
    return {
        element: int(count or 1)
        for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula)
        if element
    }


def neutral_masses(precursor: float, positive: bool | None) -> list[tuple[str, float]]:
    """Return the neutral masses a precursor could correspond to."""
    options = []
    for name, added, is_positive in ADDUCTS:
        if positive is not None and is_positive != positive:
            continue
        options.append((name, precursor - added))
    return options


def _cuts(molecule) -> list[tuple[int, ...]]:
    """Bond sets to break: single acyclic bonds one or two at a time, ring bonds in pairs."""
    breakable = [
        bond.GetIdx()
        for bond in molecule.GetBonds()
        if bond.GetBondType() == Chem.BondType.SINGLE and not bond.IsInRing()
    ]
    ring_bonds = [
        bond.GetIdx()
        for bond in molecule.GetBonds()
        if bond.GetBondType() == Chem.BondType.SINGLE and bond.IsInRing()
    ]

    cuts: list[tuple[int, ...]] = [(index,) for index in breakable]
    if len(breakable) <= PAIR_BREAK_BOND_LIMIT:
        cuts += [
            (breakable[i], breakable[j])
            for i in range(len(breakable))
            for j in range(i + 1, len(breakable))
        ]
    # A ring needs two cuts before anything falls off it.
    if len(ring_bonds) <= PAIR_BREAK_BOND_LIMIT:
        cuts += [
            (ring_bonds[i], ring_bonds[j])
            for i in range(len(ring_bonds))
            for j in range(i + 1, len(ring_bonds))
        ]
    return cuts


@lru_cache(maxsize=4096)
def fragment_masses(smiles: str) -> tuple[float, ...]:
    """Masses of the fragments this molecule could break into.

    Single bonds are cut one or two at a time; each resulting piece counts,
    with a few hydrogens allowed to migrate across the break.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ()

    cuts = _cuts(molecule)

    masses = set()
    for bond_indices in cuts:
        try:
            pieces = Chem.GetMolFrags(
                Chem.FragmentOnBonds(molecule, list(bond_indices), addDummies=False),
                asMols=True,
                sanitizeFrags=False,
            )
        except Exception:  # noqa: BLE001 - a structure we cannot cut is simply skipped
            continue
        if len(pieces) < 2:
            continue
        for piece in pieces:
            try:
                masses.add(round(ExactMolWt(piece), 3))
            except Exception:  # noqa: BLE001
                continue
    return tuple(sorted(masses))


def explain_peaks(
    smiles: str,
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    precursor: float,
    adduct_mass: float,
    positive: bool,
) -> float:
    """Fraction of the spectrum's intensity that this structure accounts for.

    Fragment ions carry the charge, so a predicted neutral fragment is
    compared against the peak as an ion: plus or minus a proton, and plus or
    minus a couple of hydrogens for transfers across the break.
    """
    neutral_fragments = fragment_masses(smiles)
    if not neutral_fragments or peak_mz.size == 0:
        return 0.0

    charge_shift = PROTON_MASS if positive else -PROTON_MASS
    predicted = np.array(
        [
            mass + charge_shift + shift * HYDROGEN_MASS
            for mass in neutral_fragments
            for shift in HYDROGEN_SHIFTS
        ]
    )
    # The surviving precursor is always present and explains nothing.
    predicted = np.append(predicted, precursor)
    predicted.sort()

    weights = np.sqrt(peak_intensity)
    nearest = np.searchsorted(predicted, peak_mz)
    explained = np.zeros(peak_mz.size, bool)
    for offset in (-1, 0):
        probe = np.clip(nearest + offset, 0, predicted.size - 1)
        explained |= np.abs(predicted[probe] - peak_mz) <= FRAGMENT_TOLERANCE
    total = weights.sum()
    return float(weights[explained].sum() / total) if total > 0 else 0.0


@lru_cache(maxsize=256)
def fragment_pieces(smiles: str) -> tuple[tuple[float, str, str, int], ...]:
    """The fragments `fragment_masses` counts, with what each one is.

    Returns (neutral mass, SMILES, formula, bonds broken) per distinct mass,
    keeping the piece made by the fewest cuts. Only used to explain an
    answer; scoring uses `fragment_masses`, which is the same enumeration.
    """
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return ()
    best: dict[float, tuple[float, str, str, int]] = {}
    for bond_indices in _cuts(molecule):
        try:
            pieces = Chem.GetMolFrags(
                Chem.FragmentOnBonds(molecule, list(bond_indices), addDummies=False),
                asMols=True,
                sanitizeFrags=False,
            )
        except Exception:  # noqa: BLE001
            continue
        if len(pieces) < 2:
            continue
        for piece in pieces:
            try:
                mass = round(ExactMolWt(piece), 3)
            except Exception:  # noqa: BLE001
                continue
            if mass in best and best[mass][3] <= len(bond_indices):
                continue
            try:
                piece.UpdatePropertyCache(strict=False)
                formula = _normalise_formula(CalcMolFormula(piece))
                text = Chem.MolToSmiles(piece)
            except Exception:  # noqa: BLE001
                formula, text = "", ""
            best[mass] = (mass, text, formula, len(bond_indices))
    return tuple(sorted(best.values()))


def ion_formula(neutral: str, hydrogens: int, positive: bool) -> str:
    """Formula of the ion: a neutral piece with hydrogens added or removed, Hill order."""
    if not neutral:
        return ""
    counts = _element_counts(neutral)
    counts["H"] = counts.get("H", 0) + hydrogens
    if counts["H"] < 0:
        return ""
    order = ["C", "H"] + sorted(e for e in counts if e not in ("C", "H"))
    text = "".join(f"{e}{counts[e] if counts[e] != 1 else ''}" for e in order if counts.get(e))
    return text + ("+" if positive else "-")


def annotate_peaks(
    smiles: str,
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    precursor: float | None,
    positive: bool,
) -> dict:
    """Which predicted fragment accounts for each peak, as `explain_peaks` counts it.

    The same matching rule and tolerance as the score, so the peaks marked
    explained here are exactly the ones the score gave credit for.
    """
    pieces = fragment_pieces(smiles)
    charge_shift = PROTON_MASS if positive else -PROTON_MASS
    predicted = [
        (mass + charge_shift + shift * HYDROGEN_MASS, piece_smiles, formula, cuts, shift)
        for mass, piece_smiles, formula, cuts in pieces
        for shift in HYDROGEN_SHIFTS
    ]
    weights = np.sqrt(np.asarray(peak_intensity, float))
    rows = []
    for mz, intensity in zip(peak_mz, peak_intensity):
        row = {"mz": float(mz), "intensity": float(intensity), "explained": False}
        if precursor is not None and abs(mz - precursor) <= FRAGMENT_TOLERANCE:
            row.update(explained=True, kind="precursor")
        else:
            near = [p for p in predicted if abs(p[0] - mz) <= FRAGMENT_TOLERANCE]
            if near:
                # Prefer the simplest story: fewest cuts and hydrogen moves, then nearest mass.
                mass, piece_smiles, formula, cuts, shift = min(
                    near, key=lambda p: (p[3], abs(p[4]), abs(p[0] - mz))
                )
                row.update(
                    explained=True,
                    kind="fragment",
                    predicted_mz=round(mass, 4),
                    error_da=round(float(mz - mass), 4),
                    fragment=piece_smiles,
                    formula=formula,
                    ion=ion_formula(formula, shift + (1 if positive else -1), positive),
                    hydrogen_shift=shift,
                    bonds_broken=cuts,
                )
        rows.append(row)
    total = weights.sum()
    explained = sum(w for w, r in zip(weights, rows) if r["explained"])
    return {
        "peaks": rows,
        "explained_fraction": float(explained / total) if total > 0 else 0.0,
        "fragments_predicted": len(pieces),
        "tolerance_da": FRAGMENT_TOLERANCE,
    }


def best_candidate(
    candidates: list[Candidate],
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    precursor: float,
    positive: bool | None,
    mass_tolerance: float = 0.5,
    formula: str = "",
) -> tuple[Candidate, float, str] | None:
    """Return the candidate that best explains the peaks, if any fits the mass."""
    scored = score_candidates(
        candidates, peak_mz, peak_intensity, precursor, positive, mass_tolerance, formula
    )
    return scored[0] if scored else None


def score_candidates(
    candidates: list[Candidate],
    peak_mz: np.ndarray,
    peak_intensity: np.ndarray,
    precursor: float,
    positive: bool | None,
    mass_tolerance: float = 0.5,
    formula: str = "",
) -> list[tuple[Candidate, float, str]]:
    """Score every candidate whose mass fits the precursor, best first.

    A formula printed on the figure is the strongest filter available: it
    rules out every candidate of a different composition outright, which no
    amount of fragment scoring could do as cleanly.
    """
    if formula:
        narrowed = [c for c in candidates if formula_matches(formula, c.formula)]
        candidates = narrowed or candidates  # an unreadable formula rules out nothing
    masses = np.array([candidate.mass for candidate in candidates])
    scored: list[tuple[float, Candidate, str]] = []

    for adduct, neutral in neutral_masses(precursor, positive):
        for index in np.flatnonzero(np.abs(masses - neutral) <= mass_tolerance):
            candidate = candidates[index]
            is_positive = adduct.endswith("+")
            score = explain_peaks(
                candidate.smiles,
                peak_mz,
                peak_intensity,
                precursor,
                precursor - neutral,
                is_positive,
            )
            scored.append((score, candidate, adduct))

    scored.sort(key=lambda item: -item[0])
    return [(candidate, score, adduct) for score, candidate, adduct in scored]
