"""Redocking: does this engine actually find poses, or just rank them?

We have no answer key for the five targets, but two of the PDB files ship with a
cofactor bound in a known position. Pulling one out of the receptor, docking it
back in and measuring how far it lands from where crystallography put it is the
standard way to validate a docking setup, and it is the only evidence we can
generate locally that the pose we submit means anything.

Two modes, because they fail for different reasons:

* **rigid** keeps the crystal conformer and searches only position and
  orientation. This tests the scoring function and the Monte Carlo search.
  Anything much above 2 A here is a bug.
* **full** throws the crystal geometry away and rebuilds the molecule from its
  SMILES, exactly as a real run does. This additionally tests whether RDKit's
  conformer set contains something close to the bound shape, which for a long
  floppy cofactor is a genuinely hard ask.

RMSD is symmetry-corrected: a phenyl ring flipped 180 degrees is the same pose.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, rdMolAlign

from biohack.bind.chem import AtomTable, canonical_type_keys
from biohack.bind.ligand import LigandFilter, prepare_ligand
from biohack.bind.pockets import Pocket
from biohack.bind.receptor import load_receptor
from biohack.bind.scoring import affinity, build_grid_maps
from biohack.bind.search import SearchSettings, dock_conformers


# The cofactors bound in the target structures, by PDB residue name.
_COFACTOR_SMILES = {
    # 6-hydroxymethyl-7,8-dihydropterin pyrophosphate
    "HH2": "NC1=NC2=C(N=C(COP(O)(=O)OP(O)(O)=O)CN2)C(=O)N1",
    # NADPH
    "NDP": (
        "NC(=O)C1=CN(C=CC1)[C@@H]1O[C@H](COP(O)(=O)OP(O)(=O)OC[C@H]2O[C@H]"
        "([C@H](OP(O)(O)=O)[C@@H]2O)n2cnc3c(N)ncnc23)[C@@H](O)[C@H]1O"
    ),
}


@dataclass(frozen=True)
class RedockResult:
    """How close a redocked cofactor landed to its crystal pose."""

    residue: str
    target_id: int
    mode: str
    rmsd: float
    affinity: float
    n_heavy_atoms: int
    n_rotatable_bonds: int

    def describe(self) -> str:
        verdict = "good" if self.rmsd <= 2.0 else "poor" if self.rmsd <= 4.0 else "failed"
        return (
            f"{self.residue} in target {self.target_id} ({self.mode}): "
            f"RMSD {self.rmsd:.2f} A [{verdict}], affinity {self.affinity:.2f} kcal/mol, "
            f"{self.n_heavy_atoms} heavy atoms, {self.n_rotatable_bonds} rotatable bonds"
        )


def _instance_key(line: str) -> tuple[str, str]:
    """Chain and residue number, which identify one copy of a hetero group."""
    return line[21], line[22:27]


def hetero_instances(pdb_path: Path, residue: str) -> list[tuple[str, str]]:
    """Every copy of a hetero residue in the file, as (chain, residue number).

    Structures routinely hold several chains, each with its own copy of the
    cofactor. Treating them as one molecule would silently produce a
    two-fragment "ligand" and a meaningless RMSD, so the caller has to pick one.
    """
    seen: list[tuple[str, str]] = []
    for line in pdb_path.read_text().splitlines():
        if line[:6] == "HETATM" and line[17:20].strip().upper() == residue.upper():
            key = _instance_key(line)
            if key not in seen:
                seen.append(key)
    return seen


def extract_hetero_molecule(
    pdb_path: Path, residue: str, instance: tuple[str, str] | None = None
) -> Chem.Mol:
    """Pull one copy of a hetero residue out of a PDB as an RDKit molecule.

    The PDB's CONECT records give the connectivity; bond orders are perceived
    from geometry, which is good enough for shape and for the element-level
    typing the scoring function uses.

    Args:
        pdb_path: the structure to read.
        residue: the hetero residue name, for example `NDP`.
        instance: which copy, as (chain, residue number). The first if omitted.
    """
    instances = hetero_instances(pdb_path, residue)
    if not instances:
        raise ValueError(f"{pdb_path} has no residue {residue}")
    instance = instance or instances[0]

    lines = [
        line
        for line in pdb_path.read_text().splitlines()
        if (
            line[:6] == "HETATM"
            and line[17:20].strip().upper() == residue.upper()
            and _instance_key(line) == instance
        )
        or line[:6] == "CONECT"
    ]

    mol = Chem.MolFromPDBBlock("\n".join(lines) + "\nEND\n", removeHs=True, sanitize=False)
    if mol is None:
        raise ValueError(f"could not read residue {residue} from {pdb_path}")
    template = _COFACTOR_SMILES.get(residue.upper())
    if template is not None:
        # A PDB file records which atoms are bonded but not the bond orders, so
        # read as it stands every bond is single and a flat aromatic cofactor
        # becomes a floppy saturated one. The orders come from the known
        # structure instead; the coordinates are untouched.
        try:
            mol = AllChem.AssignBondOrdersFromTemplate(Chem.MolFromSmiles(template), mol)
        except ValueError:
            pass  # a different molecule under the same residue name: keep it as read
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        # Perceived bond orders can leave a valence that RDKit dislikes. The
        # connectivity is still right, which is what the RMSD needs.
        Chem.SanitizeMol(
            mol,
            sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
            ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
        )
    return mol


def _box_around(coords: np.ndarray, target_id: int, margin: float = 6.0) -> Pocket:
    """A docking box that comfortably contains a reference ligand."""
    lower, upper = coords.min(axis=0) - margin, coords.max(axis=0) + margin
    return Pocket(target_id=target_id, centre=(lower + upper) / 2.0, size=upper - lower)


def redock_cofactor(
    pdb_path: Path,
    target_id: int,
    residue: str,
    mode: str = "full",
    n_conformers: int = 32,
    search: SearchSettings | None = None,
    grid_spacing: float = 0.4,
) -> RedockResult:
    """Dock a bound cofactor back into its own site and measure the error.

    Args:
        pdb_path: the target PDB.
        target_id: only used for labelling the result.
        residue: the hetero residue to redock, for example `NDP`.
        mode: `"rigid"` to search the crystal conformer's placement only, or
            `"full"` to rebuild the molecule from SMILES first.
        n_conformers: conformers generated in `"full"` mode.
        search: search effort; the defaults if omitted.
        grid_spacing: grid resolution.

    Returns:
        The symmetry-corrected RMSD and the score of the docked pose.
    """
    instances = hetero_instances(pdb_path, residue)
    if not instances:
        raise ValueError(f"{pdb_path} has no residue {residue}")
    instance = instances[0]
    reference = extract_hetero_molecule(pdb_path, residue, instance)
    reference_coords = np.asarray(reference.GetConformer().GetPositions(), dtype=float)

    # Take the cofactor out of the receptor: docking it against itself would be
    # meaningless.
    atoms = load_receptor(pdb_path).atoms
    keep = ~_atoms_matching(pdb_path, residue, atoms.coords, instance)
    receptor_atoms = AtomTable(
        coords=atoms.coords[keep],
        radius=atoms.radius[keep],
        hydrophobic=atoms.hydrophobic[keep],
        donor=atoms.donor[keep],
        acceptor=atoms.acceptor[keep],
    )

    pocket = _box_around(reference_coords, target_id)
    grids = build_grid_maps(
        receptor_atoms, pocket, set(canonical_type_keys()), spacing=grid_spacing
    )

    smiles = Chem.MolToSmiles(Chem.RemoveHs(reference))
    # The cofactors are far outside normal drug-likeness; validation is exactly
    # the case where the filter should not get in the way.
    relaxed = LigandFilter(
        max_molecular_weight=2000.0, max_heavy_atoms=200, max_rotatable_bonds=60
    )
    ligand = prepare_ligand(
        smiles, n_conformers=1 if mode == "rigid" else n_conformers, limits=relaxed
    )

    if mode == "rigid":
        # Replace the generated conformer with the crystal one, matched atom for
        # atom, so the search starts from the right shape in the wrong place.
        match = _skeleton(ligand.mol).GetSubstructMatch(_skeleton(reference))
        if not match:
            raise ValueError("could not map the crystal structure onto the rebuilt molecule")
        order = np.argsort(np.asarray(match))
        crystal = reference_coords[order]
        conformers = (crystal - crystal.mean(axis=0))[None, :, :]
    else:
        conformers = ligand.conformers

    # Rigid mode deliberately keeps the torsions frozen: its job is to test the
    # scoring function and the placement search on a known-correct shape.
    pose = dock_conformers(
        conformers,
        ligand.atoms,
        grids,
        tree=None if mode == "rigid" else ligand.torsions,
        settings=search,
    )

    rmsd = _symmetry_corrected_rmsd(ligand, pose.conformer_index, pose.coords, reference)
    return RedockResult(
        residue=residue.upper(),
        target_id=target_id,
        mode=mode,
        rmsd=rmsd,
        affinity=affinity(pose.raw_energy, ligand.n_rotatable_bonds),
        n_heavy_atoms=int(len(ligand.atoms)),
        n_rotatable_bonds=ligand.n_rotatable_bonds,
    )


def _atoms_matching(
    pdb_path: Path, residue: str, coords: np.ndarray, instance: tuple[str, str]
) -> np.ndarray:
    """Boolean mask of which receptor atoms are the copy we are redocking.

    Matched on coordinates, because `load_receptor` does not keep residue names
    on the typed table. Only the one copy is removed: the others sit in other
    chains' sites and are part of the structure the ligand has to fit.
    """
    wanted = {
        (round(float(line[30:38]), 3), round(float(line[38:46]), 3), round(float(line[46:54]), 3))
        for line in pdb_path.read_text().splitlines()
        if line[:6] == "HETATM"
        and line[17:20].strip().upper() == residue.upper()
        and _instance_key(line) == instance
    }
    return np.array(
        [tuple(np.round(coord, 3)) in wanted for coord in coords], dtype=bool
    )


def _symmetry_corrected_rmsd(
    ligand, conformer_index: int, coords: np.ndarray, reference: Chem.Mol
) -> float:
    """Heavy-atom RMSD between a docked pose and a crystal structure.

    `CalcRMS` takes molecular symmetry into account and, unlike `GetBestRMS`,
    does not superimpose first — which is the point: we are asking where in the
    protein the pose landed, not whether its shape is right.
    """
    probe = Chem.RemoveHs(Chem.Mol(ligand.mol))
    conformer = Chem.Conformer(probe.GetNumAtoms())
    for index in range(probe.GetNumAtoms()):
        conformer.SetAtomPosition(index, coords[index].tolist())
    single = Chem.Mol(probe)
    single.RemoveAllConformers()
    single.AddConformer(Chem.Conformer(conformer), assignId=True)
    # Compared as bare skeletons: the rebuilt molecule and the crystal one are
    # the same atoms and bonds, but can differ in which tautomer was drawn.
    single, reference = _skeleton(single, keep_conformer=True), _skeleton(reference, keep_conformer=True)
    try:
        return float(rdMolAlign.CalcRMS(single, reference))
    except RuntimeError:
        return float("nan")  # not the same molecule: no meaningful RMSD


def _skeleton(mol: Chem.Mol, keep_conformer: bool = False) -> Chem.Mol:
    """Heavy atoms joined by plain single bonds: elements and connectivity only."""
    skeleton = Chem.RWMol()
    heavy = [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1]
    index = {old: skeleton.AddAtom(Chem.Atom(mol.GetAtomWithIdx(old).GetAtomicNum())) for old in heavy}
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if begin in index and end in index:
            skeleton.AddBond(index[begin], index[end], Chem.BondType.SINGLE)
    for atom in skeleton.GetAtoms():
        atom.SetNoImplicit(True)
    result = skeleton.GetMol()
    result.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(result)
    if keep_conformer and mol.GetNumConformers():
        positions = mol.GetConformer().GetPositions()
        conformer = Chem.Conformer(len(heavy))
        for old, new in index.items():
            conformer.SetAtomPosition(new, positions[old].tolist())
        result.AddConformer(conformer, assignId=True)
    return result
