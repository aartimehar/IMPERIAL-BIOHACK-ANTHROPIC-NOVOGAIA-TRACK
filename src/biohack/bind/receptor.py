"""Turn a target PDB file into typed receptor atoms, offline.

We parse the PDB by column, which is all the format guarantees, and avoid any
receptor-preparation binary. Two judgement calls are made here and both are
visible in the output of ``biohack-bind prepare``:

* **What to keep.** Protein and nucleic residues always. Waters are dropped, as
  is the usual crystallisation junk (glycerol, formate, sulfate, ...), because
  they are artefacts of the experiment and not part of the site. Cofactors and
  metals *are* kept: NADPH filling half of target 1's cleft is a real wall that
  a ligand has to dock around, and deleting it would invent space.
* **How to type atoms without hydrogens.** PDB files from crystallography have
  no hydrogens, so donor/acceptor character is inferred from element, residue and
  atom name, and a carbon is called polar when it has an N or O neighbour within
  bonding distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from biohack.bind.chem import (
    XS_RADII,
    AtomTable,
    HALOGENS,
    METALS,
    is_scored_element,
    xs_radius,
)

# Solvent and crystallisation additives. These sit in the density because of how
# the crystal was grown, not because they belong to the protein, so docking
# against them would be docking against the experiment.
SOLVENT_RESIDUES: frozenset[str] = frozenset(
    {
        "HOH", "DOD", "WAT", "GOL", "EDO", "PEG", "PG4", "PGE", "1PE", "SO4",
        "PO4", "FMT", "ACT", "ACY", "DMS", "MPD", "TRS", "EPE", "IMD", "BME",
        "MES", "CIT", "TLA", "NO3", "AZI", "CAC", "BCT", "IOD", "CL", "BR",
        "NH4", "UNX",
    }
)

# The 20 standard residues plus the common variants, used to spot "protein".
_AMINO_ACIDS: frozenset[str] = frozenset(
    {
        "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
        "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
        "MSE", "SEC", "PYL", "HID", "HIE", "HIP", "CYX", "ASH", "GLH", "LYN",
    }
)

# Side-chain oxygens that carry a hydroxyl hydrogen, so they donate as well as
# accept. Everything else in a protein (backbone C=O, Asp/Glu carboxylates) only
# accepts.
_HYDROXYL_ATOMS: frozenset[tuple[str, str]] = frozenset(
    {("SER", "OG"), ("THR", "OG1"), ("TYR", "OH")}
)

# Protein nitrogens that have a lone pair free to accept a hydrogen bond. Only
# the histidine ring nitrogens do: the backbone nitrogen is an amide, lysine and
# arginine are protonated, asparagine, glutamine and tryptophan are amide or
# pyrrole-like. Treating every nitrogen as an acceptor awards the heaviest term
# in the scoring function to contacts that would not make a hydrogen bond.
_ACCEPTING_PROTEIN_NITROGENS: frozenset[tuple[str, str]] = frozenset(
    {("HIS", "ND1"), ("HIS", "NE2"), ("HID", "NE2"), ("HIE", "ND1")}
)

# Proline's backbone nitrogen carries no hydrogen and is a tertiary amide, so it
# neither donates nor accepts.
_PROLINE = frozenset({"PRO"})

# Longest distance we will call a bond when looking for a carbon's neighbours.
_BOND_CUTOFF = 1.85


@dataclass(frozen=True)
class Receptor:
    """A prepared receptor: typed atoms plus enough provenance to explain them."""

    name: str
    atoms: AtomTable
    kept_hetero: dict[str, int]
    """Non-water hetero residues retained, as ``{residue name: atom count}``."""
    dropped_hetero: dict[str, int]
    """Hetero residues discarded as solvent, same shape."""
    n_protein_atoms: int

    def __len__(self) -> int:
        return len(self.atoms)


@dataclass(frozen=True)
class _RawAtom:
    residue: str
    atom_name: str
    element: str
    coord: tuple[float, float, float]
    is_hetero: bool


def _element_of(line: str, atom_name: str) -> str:
    """Element symbol for a PDB atom line.

    Columns 77-78 hold it when the file is well formed. When they are blank we
    fall back to the atom name, which in PDB format is right-justified so that a
    two-letter element starts in column 13.
    """
    element = line[76:78].strip()
    if element:
        return element.upper()

    # No element column, so the element has to come from the atom name, and
    # that is genuinely ambiguous: "CA" is a calcium ion or an alpha carbon
    # depending on the file. Two rules settle it without guessing.
    stripped = atom_name.lstrip("0123456789")
    two = stripped[:2].upper()

    # A monoatomic ion is conventionally given a residue name equal to its
    # element, which is the one unambiguous signal available here.
    residue = line[17:20].strip().upper()
    if two and residue == two and (two in METALS or two in XS_RADII):
        return two

    # Otherwise prefer the one-letter reading, which is right for every protein
    # atom. Only fall back to two letters for a symbol that cannot be a protein
    # atom anyway.
    one = stripped[:1].upper()
    if one in XS_RADII:
        return one
    if two in METALS or two in XS_RADII:
        return two
    return one


def parse_pdb(path: Path, keep_waters: bool = False) -> list[_RawAtom]:
    """Read ATOM/HETATM records, keeping one altloc and dropping hydrogens."""
    atoms: list[_RawAtom] = []
    with path.open() as handle:
        for line in handle:
            record = line[:6]
            if record not in ("ATOM  ", "HETATM"):
                continue
            altloc = line[16]
            if altloc not in (" ", "A", "1"):
                continue  # keep a single conformation of disordered side chains
            atom_name = line[12:16].strip()
            residue = line[17:20].strip().upper()
            element = _element_of(line, atom_name)
            if element in ("H", "D"):
                continue
            if not is_scored_element(element):
                continue
            is_hetero = record == "HETATM" and residue not in _AMINO_ACIDS
            if is_hetero and residue in SOLVENT_RESIDUES:
                if not (keep_waters and residue in ("HOH", "DOD", "WAT")):
                    continue
            atoms.append(
                _RawAtom(
                    residue=residue,
                    atom_name=atom_name,
                    element=element,
                    coord=(float(line[30:38]), float(line[38:46]), float(line[46:54])),
                    is_hetero=is_hetero,
                )
            )
    return atoms


def _type_atoms(raw: list[_RawAtom]) -> AtomTable:
    """Assign radii and hydrogen-bond / hydrophobic flags to parsed atoms."""
    coords = np.array([a.coord for a in raw], dtype=float)
    elements = [a.element for a in raw]
    n = len(raw)

    radius = np.array([xs_radius(e) for e in elements], dtype=float)
    hydrophobic = np.zeros(n, dtype=bool)
    donor = np.zeros(n, dtype=bool)
    acceptor = np.zeros(n, dtype=bool)

    # A carbon is hydrophobic unless it is bonded to nitrogen or oxygen. With no
    # bond records in a PDB we use distance: anything within 1.85 A of a carbon
    # is bonded to it.
    polar_neighbours = np.array([e in ("N", "O") for e in elements], dtype=bool)
    tree = cKDTree(coords)
    pairs = tree.query_pairs(_BOND_CUTOFF, output_type="ndarray")
    has_polar_neighbour = np.zeros(n, dtype=bool)
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        has_polar_neighbour[i] |= polar_neighbours[j]
        has_polar_neighbour[j] |= polar_neighbours[i]

    for index, atom in enumerate(raw):
        element = atom.element
        if element == "C":
            hydrophobic[index] = not has_polar_neighbour[index]
        elif element in HALOGENS:
            hydrophobic[index] = True
        elif element == "N":
            if atom.is_hetero:
                # Cofactors come with no bond orders, so we cannot tell an amide
                # from a pyridine here and fall back to marking both. They are a
                # small minority of receptor atoms.
                donor[index] = True
                acceptor[index] = True
            else:
                # Almost every protein nitrogen carries a hydrogen; the backbone
                # nitrogen of proline is the exception.
                donor[index] = not (
                    atom.residue in _PROLINE and atom.atom_name == "N"
                )
                acceptor[index] = (
                    atom.residue,
                    atom.atom_name,
                ) in _ACCEPTING_PROTEIN_NITROGENS
        elif element == "O":
            acceptor[index] = True
            if (atom.residue, atom.atom_name) in _HYDROXYL_ATOMS:
                donor[index] = True
            elif atom.residue in ("HOH", "DOD", "WAT"):
                donor[index] = True
        elif element in METALS:
            donor[index] = True
        # S and P are polar in Vina's typing: neither hydrophobic nor H-bonding.

    return AtomTable(
        coords=coords,
        radius=radius,
        hydrophobic=hydrophobic,
        donor=donor,
        acceptor=acceptor,
    )


def load_receptor(path: Path, keep_waters: bool = False) -> Receptor:
    """Parse and type one target PDB.

    Args:
        path: the `target_<n>.pdb` file.
        keep_waters: keep crystallographic waters as part of the receptor.
            Off by default: a water in the site is usually displaced by the
            ligand, so leaving them in blocks poses that are actually fine.
    """
    raw = parse_pdb(path, keep_waters=keep_waters)
    if not raw:
        raise ValueError(f"{path} yielded no usable atoms")

    kept_hetero: dict[str, int] = {}
    for atom in raw:
        if atom.is_hetero:
            kept_hetero[atom.residue] = kept_hetero.get(atom.residue, 0) + 1

    dropped_hetero: dict[str, int] = {}
    with path.open() as handle:
        for line in handle:
            if line[:6] != "HETATM":
                continue
            residue = line[17:20].strip().upper()
            if residue in SOLVENT_RESIDUES and residue not in kept_hetero:
                dropped_hetero[residue] = dropped_hetero.get(residue, 0) + 1

    return Receptor(
        name=path.stem,
        atoms=_type_atoms(raw),
        kept_hetero=kept_hetero,
        dropped_hetero=dropped_hetero,
        n_protein_atoms=sum(1 for a in raw if not a.is_hetero),
    )
