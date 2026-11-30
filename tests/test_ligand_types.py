"""Every ligand atom type must have a grid map built for it.

Grid maps are built once per target from a fixed list of atom types. A type
the typing rules can produce but the list leaves out is not a slightly wrong
score: scoring raises `KeyError` and the run stops. Before this was fixed,
the list had no entry for a nitrogen that donates without accepting — an
amide N-H — and 57% of the molecules we dock contain one.
"""

from __future__ import annotations

import pytest
from rdkit import RDLogger

from biohack.bind.chem import canonical_type_keys
from biohack.bind.ligand import LigandFilter, prepare_ligand

RDLogger.DisableLog("rdApp.*")

# One molecule per typing branch the rules in `biohack.bind.ligand` can take.
MOLECULES = {
    "amide N-H (donor, lone pair conjugated away)": "CC(=O)Nc1ccccc1",
    "sulfonamide N-H": "Cc1ccc(S(=O)(=O)Nc2ccccc2)cc1",
    "pyrrole N-H (lone pair in the ring)": "O=C(Cc1cc[nH]c1)Nc1ccccc1",
    "pyridine N (acceptor, no hydrogen)": "O=C(Nc1ccccc1)c1cccnc1",
    "quaternary N (neither)": "C[N+](C)(C)CCOC(=O)c1ccccc1",
    "nitro N (neither)": "O=[N+]([O-])c1ccccc1",
    "primary amine (donor and acceptor)": "NCCc1ccccc1",
    "hydroxyl and carbonyl oxygen": "OCC(=O)c1ccccc1",
    "every halogen": "FC(F)(F)c1ccc(Cl)c(Br)c1I",
    "sulfur and phosphorus": "CSCCOP(=O)(O)O",
}


@pytest.mark.parametrize("smiles", MOLECULES.values(), ids=list(MOLECULES))
def test_every_atom_type_has_a_grid_map(smiles: str):
    known = set(canonical_type_keys())
    ligand = prepare_ligand(smiles, n_conformers=1, limits=LigandFilter())
    for key in ligand.atoms.type_keys():
        assert key in known, f"no grid map for {key} in {smiles}"


def test_the_list_holds_no_duplicates():
    keys = canonical_type_keys()
    assert len(keys) == len(set(keys))
