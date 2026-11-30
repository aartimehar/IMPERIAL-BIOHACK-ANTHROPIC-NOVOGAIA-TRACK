"""Shared atom typing for the Vina scoring function.

Vina scores heavy atoms only, and each atom needs four properties:

* an X-Score radius, used to turn a centre-to-centre distance into a *surface*
  distance ``s = r_ij - R_i - R_j``;
* whether it is hydrophobic (carbon not bonded to N/O, or a halogen);
* whether it can donate a hydrogen bond;
* whether it can accept one.

Receptor atoms get these from `biohack.bind.receptor`, ligand atoms from
`biohack.bind.ligand`. Both end up as the same small record so the scoring code
does not care where an atom came from.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# X-Score van der Waals radii, in angstrom. Vina's `xs_radius`.
XS_RADII: dict[str, float] = {
    "C": 1.9,
    "N": 1.8,
    "O": 1.7,
    "S": 2.0,
    "P": 2.1,
    "F": 1.5,
    "CL": 1.8,
    "BR": 2.0,
    "I": 2.2,
}

# Everything Vina lumps together as "metal" (its `Met_D` type): radius 1.2, not
# hydrophobic, and treated as a hydrogen bond donor towards whatever it
# coordinates.
METALS: frozenset[str] = frozenset(
    {
        "MG", "MN", "ZN", "CA", "FE", "NI", "CO", "CU", "NA", "K",
        "CD", "HG", "MO", "W", "V", "CR", "SR", "BA", "AL",
    }
)
METAL_RADIUS = 1.2

HALOGENS: frozenset[str] = frozenset({"F", "CL", "BR", "I"})

# Vina's default weights (AutoDock Vina 1.2, `vina` scoring function).
W_GAUSS1 = -0.035579
W_GAUSS2 = -0.005156
W_REPULSION = 0.840245
W_HYDROPHOBIC = -0.035069
W_HBOND = -0.587439
W_ROT = 0.058460

# Vina ignores pairs further apart than 8 A of surface distance.
CUTOFF = 8.0


def xs_radius(element: str) -> float:
    """X-Score radius for an element symbol (case-insensitive)."""
    key = element.strip().upper()
    if key in METALS:
        return METAL_RADIUS
    return XS_RADII.get(key, 1.9)


def is_scored_element(element: str) -> bool:
    """True for heavy atoms Vina scores. Hydrogens and unknowns are dropped."""
    key = element.strip().upper()
    return key in XS_RADII or key in METALS


def canonical_type_keys() -> list[tuple[float, bool, bool, bool]]:
    """Every ligand atom type our typing rules can produce.

    Grid maps are built per ligand atom type, so fixing the set up front means
    a target's maps are computed once and reused for every molecule, instead
    of being rebuilt whenever a new element turns up. The cost of the few
    types that go unused is a few megabytes.

    The list has to cover every combination the typing rules in `ligand` can
    actually produce, not every combination that looks sensible. A nitrogen's
    donor and acceptor flags are decided independently — it has a hydrogen or
    it does not, and its lone pair is free or it is not — so all four
    combinations occur, and an amide N-H (donor, no lone pair) is one of the
    commonest groups in the whole candidate set. A type left out of this list
    is not a bad score; it is a `KeyError` that stops the run.

    Metals are absent on purpose: `prepare_ligand` refuses a molecule that
    contains one, so no ligand atom ever carries the metal radius.
    """
    return [
        (1.9, True, False, False),  # C, hydrophobic
        (1.9, False, False, False),  # C, bonded to N or O
        (1.8, False, False, False),  # N, neither: pyridinium, nitro
        (1.8, False, False, True),  # N, acceptor only
        (1.8, False, True, False),  # N, donor only: amide, sulfonamide, pyrrole
        (1.8, False, True, True),  # N with a hydrogen and a free lone pair
        (1.7, False, False, True),  # O, acceptor only
        (1.7, False, True, True),  # O with a hydrogen
        (2.0, False, False, False),  # S
        (2.1, False, False, False),  # P
        (1.5, True, False, False),  # F
        (1.8, True, False, False),  # Cl
        (2.0, True, False, False),  # Br
        (2.2, True, False, False),  # I
    ]


@dataclass(frozen=True)
class AtomTable:
    """Typed heavy atoms, as parallel arrays.

    Attributes:
        coords: ``(n, 3)`` float array of coordinates in angstrom.
        radius: ``(n,)`` X-Score radii.
        hydrophobic: ``(n,)`` bool.
        donor: ``(n,)`` bool, can donate a hydrogen bond.
        acceptor: ``(n,)`` bool, can accept one.
    """

    coords: np.ndarray
    radius: np.ndarray
    hydrophobic: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray

    def __len__(self) -> int:
        return len(self.radius)

    def type_keys(self) -> list[tuple[float, bool, bool, bool]]:
        """One hashable key per atom; atoms sharing a key share a grid map."""
        return [
            (float(r), bool(h), bool(d), bool(a))
            for r, h, d, a in zip(
                self.radius, self.hydrophobic, self.donor, self.acceptor, strict=True
            )
        ]
