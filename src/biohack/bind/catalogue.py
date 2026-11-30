"""Looking a structure up locally when `structures.csv` gives only a key.

The submission format allows either column: a row may carry a SMILES, an
InChIKey skeleton, or both. We can only dock a structure, so a row with just a
key would otherwise be thrown away — which would be a silly way to lose a
target, given that both reference sets we were given are sitting on disk and
between them name most of the molecules in play.

So we build an index from the local files: the 1,500 candidate structures, and
the SMILES recorded against each spectrum in the reference library. Both are
files in `data/`. Nothing is fetched.
"""

from __future__ import annotations

from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def inchikey14(key: str) -> str:
    """The first block of an InChIKey: connectivity, ignoring stereochemistry."""
    return key.strip().split("-")[0].upper()


def read_candidate_index(path: Path) -> dict[str, str]:
    """Index `candidates.csv` by InChIKey skeleton.

    The file has no key column, so the keys are computed. That costs a couple
    of seconds for 1,500 molecules and saves depending on a key format we were
    never promised.
    """
    import csv

    index: dict[str, str] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            smiles = (row.get("smiles") or "").strip()
            if not smiles:
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                continue
            try:
                key = Chem.MolToInchiKey(mol)
            except Exception:
                continue
            if key:
                index.setdefault(inchikey14(key), smiles)
    return index


def read_library_index(path: Path) -> dict[str, str]:
    """Index the reference library's MGF by InChIKey skeleton.

    Only the `INCHIKEY=` and `SMILES=` header lines are read; the peaks are of
    no interest here. Parsed by hand rather than with an MGF library because
    this is two string comparisons and we already depend on enough.
    """
    index: dict[str, str] = {}
    key = smiles = ""
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line == "BEGIN IONS":
                key = smiles = ""
            elif line.startswith("INCHIKEY="):
                key = inchikey14(line[len("INCHIKEY=") :])
            elif line.startswith("SMILES="):
                smiles = line[len("SMILES=") :].strip()
            elif line == "END IONS" and key and smiles:
                index.setdefault(key, smiles)
    return index


def build_catalogue(
    candidates: Path | None = None, library: Path | None = None
) -> dict[str, str]:
    """Merge whichever local reference files are present into one index.

    Missing files are skipped rather than raising: the catalogue is a
    convenience for filling in blanks, and a run with neither file present
    should still work for every row that already has a SMILES.
    """
    catalogue: dict[str, str] = {}
    if library is not None and library.exists():
        catalogue.update(read_library_index(library))
    if candidates is not None and candidates.exists():
        # Candidates win ties: the molecules with no spectra are the ones the
        # identification step is most likely to have named by key alone.
        catalogue.update(read_candidate_index(candidates))
    return catalogue
