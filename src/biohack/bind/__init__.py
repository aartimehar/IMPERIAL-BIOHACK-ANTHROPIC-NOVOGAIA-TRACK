"""Protein-ligand docking: which spectrum's molecule binds each of the five targets.

The whole subpackage runs offline with no external binaries. Rather than shelling
out to AutoDock Vina or smina, we re-implement the Vina scoring function and a
rigid-conformer Monte Carlo search in NumPy (see `scoring` and `search`). That
keeps the pipeline installable on any platform `uv sync` supports and makes the
scoring we rank on fully readable, which matters more here than the last tenth of
a kcal/mol.

Entry point: `biohack-bind` (see `cli`).
"""

from biohack.bind.pockets import Pocket, read_pockets

__all__ = ["Pocket", "read_pockets"]
