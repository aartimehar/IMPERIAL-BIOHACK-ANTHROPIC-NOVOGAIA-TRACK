"""SMILES to docked-ready ligands: filtering, 3D conformers and atom typing.

We dock rigid conformers rather than growing a torsion tree, so the flexibility
of a molecule is represented by the *set* of conformers RDKit generates for it.
Everything in here is local: ETKDG embedding and an MMFF minimisation, no
external conformer service and no lookups.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

from biohack.bind.chem import AtomTable, HALOGENS, METALS, xs_radius
from biohack.bind.torsions import TorsionTree, build_torsion_tree

RDLogger.DisableLog("rdApp.*")

# Elements we are willing to dock. The Vina scoring function has no parameters
# for anything else, so a molecule containing one cannot be scored honestly.
DOCKABLE_ELEMENTS: frozenset[str] = frozenset({"C", "N", "O", "S", "P", "F", "CL", "BR", "I"})


@dataclass(frozen=True)
class LigandFilter:
    """Bounds on what counts as a plausible small-molecule binder.

    The defaults are deliberately looser than Lipinski: these are natural
    products, which are routinely heavier and greasier than synthetic drugs, and
    the only job of the filter is to keep the docking run finite. Anything
    rejected is reported rather than silently dropped.
    """

    max_molecular_weight: float = 900.0
    min_heavy_atoms: int = 8
    max_heavy_atoms: int = 70
    max_rotatable_bonds: int = 15
    max_abs_formal_charge: int = 2


@dataclass(frozen=True)
class Ligand:
    """One molecule, embedded and typed, ready for docking.

    Attributes:
        smiles: canonical SMILES, the key this molecule is cached under.
        inchikey14: the 14-character skeleton of the InChIKey, for grouping.
        conformers: ``(n_conf, n_atoms, 3)`` heavy-atom coordinates, each
            centred on its own centroid so a pose is "orientation plus a box
            position" with no hidden offset.
        atoms: typing for the heavy atoms, in the order used by `conformers`.
        n_rotatable_bonds: the number of torsions actually searched, which is
            what feeds Vina's flexibility penalty.
        torsions: the rotatable bonds, for the flexible refinement stage.
        mol: the RDKit molecule, with conformers attached, for SDF output.
    """

    smiles: str
    inchikey14: str
    conformers: np.ndarray
    atoms: AtomTable
    n_rotatable_bonds: int
    torsions: TorsionTree
    mol: Chem.Mol

    @property
    def bounding_radius(self) -> float:
        """Distance from the centroid to the furthest atom, over all conformers.

        Used only to rule out molecules that cannot fit the box whatever we do
        with them.
        """
        return float(np.max(np.linalg.norm(self.conformers, axis=2)))


class LigandError(ValueError):
    """A molecule could not be prepared for docking; the message says why."""


def inchikey14_of(mol: Chem.Mol) -> str:
    """First block of the InChIKey: the connectivity, ignoring stereochemistry."""
    try:
        key = Chem.MolToInchiKey(mol)
    except Exception:  # pragma: no cover - RDKit InChI is optional at build time
        return ""
    return key.split("-")[0] if key else ""


def check_druglike(mol: Chem.Mol, limits: LigandFilter) -> None:
    """Raise `LigandError` if a molecule is outside the docking bounds."""
    elements = {atom.GetSymbol().upper() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1}
    unsupported = elements - DOCKABLE_ELEMENTS
    if unsupported:
        raise LigandError(f"unscorable element(s): {','.join(sorted(unsupported))}")

    heavy = mol.GetNumHeavyAtoms()
    if heavy < limits.min_heavy_atoms:
        raise LigandError(f"too small: {heavy} heavy atoms")
    if heavy > limits.max_heavy_atoms:
        raise LigandError(f"too large: {heavy} heavy atoms")

    weight = Descriptors.MolWt(mol)
    if weight > limits.max_molecular_weight:
        raise LigandError(f"too heavy: {weight:.0f} Da")

    rotatable = rdMolDescriptors.CalcNumRotatableBonds(mol, strict=True)
    if rotatable > limits.max_rotatable_bonds:
        raise LigandError(f"too floppy: {rotatable} rotatable bonds")

    charge = abs(Chem.GetFormalCharge(mol))
    if charge > limits.max_abs_formal_charge:
        raise LigandError(f"charge {charge:+d} out of range")


def _nitrogen_accepts(atom: Chem.Atom) -> bool:
    """Whether a nitrogen has a lone pair available to accept a hydrogen bond.

    Not every nitrogen does, and treating them all as acceptors is expensive:
    the hydrogen-bond term is the heaviest-weighted one in the scoring
    function, so it systematically over-scores amide- and amine-rich molecules
    and biases the ranking towards them.

    A nitrogen does not accept when its lone pair is spoken for:

    * it carries a positive formal charge (ammonium, guanidinium, pyridinium);
    * it is an amide or sulfonamide nitrogen, the lone pair being conjugated
      into the adjacent carbonyl or sulfonyl;
    * it is a pyrrole-type aromatic nitrogen, the lone pair being part of the
      aromatic sextet.
    """
    if atom.GetFormalCharge() > 0:
        return False
    if atom.GetIsAromatic() and atom.GetTotalDegree() - atom.GetTotalNumHs() >= 3:
        return False  # three ring/substituent bonds: the lone pair is in the ring
    if atom.GetIsAromatic() and atom.GetDegree() >= 3:
        return False
    for neighbour in atom.GetNeighbors():
        if neighbour.GetSymbol() not in ("C", "S", "P"):
            continue
        for bond in neighbour.GetBonds():
            other = bond.GetOtherAtom(neighbour)
            if other.GetIdx() == atom.GetIdx():
                continue
            if bond.GetBondType() == Chem.BondType.DOUBLE and other.GetSymbol() in ("O", "S"):
                return False  # amide, sulfonamide, phosphoramide
    return True


def _type_atoms(mol: Chem.Mol, heavy_indices: list[int]) -> AtomTable:
    """Vina typing for ligand heavy atoms, in `heavy_indices` order.

    Unlike the receptor we have a real molecular graph here, so "carbon bonded
    to a heteroatom" and "has a hydrogen" are exact rather than inferred.
    """
    n = len(heavy_indices)
    radius = np.empty(n, dtype=float)
    hydrophobic = np.zeros(n, dtype=bool)
    donor = np.zeros(n, dtype=bool)
    acceptor = np.zeros(n, dtype=bool)

    for position, index in enumerate(heavy_indices):
        atom = mol.GetAtomWithIdx(index)
        element = atom.GetSymbol().upper()
        radius[position] = xs_radius(element)
        if element == "C":
            hydrophobic[position] = not any(
                neighbour.GetSymbol().upper() in ("N", "O")
                for neighbour in atom.GetNeighbors()
            )
        elif element in HALOGENS:
            hydrophobic[position] = True
        elif element in ("N", "O"):
            # The molecule has had explicit hydrogens added by now, so implicit
            # counts are zero and the attached hydrogens have to be counted as
            # neighbours. Getting this wrong silently removes every ligand
            # hydrogen bond from the score.
            donor[position] = any(
                neighbour.GetAtomicNum() == 1 for neighbour in atom.GetNeighbors()
            ) or atom.GetTotalNumHs() > 0
            # Oxygen essentially always has a free lone pair; nitrogen often
            # does not.
            acceptor[position] = element == "O" or _nitrogen_accepts(atom)
        elif element in METALS:
            donor[position] = True
        # S and P stay polar with no hydrogen bonding, as in Vina.

    coords = np.zeros((n, 3))  # filled per conformer; the table only carries types
    return AtomTable(
        coords=coords,
        radius=radius,
        hydrophobic=hydrophobic,
        donor=donor,
        acceptor=acceptor,
    )


def prepare_ligand(
    smiles: str,
    n_conformers: int = 16,
    limits: LigandFilter | None = None,
    random_seed: int = 0xB10,
) -> Ligand:
    """Parse, filter, embed and type one SMILES string.

    Args:
        smiles: the molecule, as written in `structures.csv` or `candidates.csv`.
        n_conformers: how many conformers to search over. More conformers is a
            better model of flexibility and a linearly longer run.
        limits: the drug-likeness bounds; the defaults if omitted.
        random_seed: fixed so a rerun reproduces the same answers.

    Raises:
        LigandError: the molecule cannot be parsed, is out of bounds, or will
            not embed in 3D.
    """
    limits = limits or LigandFilter()

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise LigandError("unparsable SMILES")
    mol = Chem.AddHs(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    check_druglike(mol, limits)

    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.pruneRmsThresh = 0.5
    params.useSmallRingTorsions = True
    conformer_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=params))
    if not conformer_ids:
        # Distance-geometry sometimes fails on strained macrocycles; retrying
        # without the ETKDG torsion preferences usually gets something usable.
        fallback = AllChem.ETKDGv3()
        fallback.randomSeed = random_seed
        fallback.useRandomCoords = True
        conformer_ids = list(
            AllChem.EmbedMultipleConfs(mol, numConfs=n_conformers, params=fallback)
        )
    if not conformer_ids:
        raise LigandError("could not embed a 3D conformer")

    try:
        AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=400)
    except Exception:
        AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=400)

    heavy_indices = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    conformers = np.stack(
        [
            np.asarray(mol.GetConformer(cid).GetPositions(), dtype=float)[heavy_indices]
            for cid in conformer_ids
        ]
    )
    # Centre every conformer so that the search's translation parameter is the
    # position of the ligand centroid in the box, with nothing added to it.
    conformers -= conformers.mean(axis=1, keepdims=True)

    atoms = _type_atoms(mol, heavy_indices)
    torsions = build_torsion_tree(
        mol, heavy_indices, atoms.hydrophobic, atoms.donor, atoms.acceptor, atoms.radius
    )
    return Ligand(
        smiles=Chem.MolToSmiles(Chem.RemoveHs(mol)),
        inchikey14=inchikey14_of(Chem.RemoveHs(mol)),
        conformers=conformers,
        atoms=atoms,
        # Vina's entropy penalty counts the torsions it actually searches, so
        # ours counts the ones we actually search.
        n_rotatable_bonds=torsions.n_torsions,
        torsions=torsions,
        mol=mol,
    )


def pose_to_molblock(ligand: Ligand, conformer_index: int, coords: np.ndarray, name: str) -> str:
    """Write one docked pose as an SDF record in the receptor's frame.

    Hydrogens are placed by re-minimising them against the frozen heavy-atom
    pose, so the SDF is a chemically sensible molecule rather than a bare
    skeleton. Heavy-atom positions, which are what RMSD is measured on, are the
    docked ones and are not moved.
    """
    mol = Chem.Mol(ligand.mol)
    conformer = mol.GetConformer(int(conformer_index))
    heavy_indices = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]

    # Move hydrogens with the rigid-body transform that took the stored
    # conformer to the docked pose, then let only the hydrogens relax.
    stored = np.asarray(conformer.GetPositions(), dtype=float)
    rotation, translation = _kabsch(stored[heavy_indices], coords)
    moved = stored @ rotation.T + translation
    for index in range(mol.GetNumAtoms()):
        conformer.SetAtomPosition(index, moved[index].tolist())
    for position, index in enumerate(heavy_indices):
        conformer.SetAtomPosition(index, coords[position].tolist())

    try:
        field = AllChem.MMFFGetMoleculeForceField(
            mol, AllChem.MMFFGetMoleculeProperties(mol), confId=int(conformer_index)
        )
        if field is not None:
            for index in heavy_indices:
                field.AddFixedPoint(index)
            field.Minimize(maxIts=200)
    except Exception:
        pass  # a tidier hydrogen layout is a nicety, not a requirement

    single = Chem.Mol(mol)
    single.RemoveAllConformers()
    single.AddConformer(Chem.Conformer(mol.GetConformer(int(conformer_index))), assignId=True)
    single.SetProp("_Name", name)
    return Chem.MolToMolBlock(single)


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares rigid transform taking `source` onto `target`."""
    source_centre = source.mean(axis=0)
    target_centre = target.mean(axis=0)
    covariance = (source - source_centre).T @ (target - target_centre)
    u, _, vt = np.linalg.svd(covariance)
    sign = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, sign])
    rotation = vt.T @ correction @ u.T
    return rotation, target_centre - rotation @ source_centre
