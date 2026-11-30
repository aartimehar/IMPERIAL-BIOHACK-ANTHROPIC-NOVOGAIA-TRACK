"""The five docking boxes, read from `data/proteins/pockets.csv`.

The organisers give the binding-site centre and box size for every target, so
there is no pocket detection to do: the box is the search space, exactly as a
docking program wants it.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Pocket:
    """A docking box for one target."""

    target_id: int
    centre: np.ndarray  # (3,) box centre in the PDB's coordinate frame
    size: np.ndarray  # (3,) box edge lengths in angstrom

    @property
    def lower(self) -> np.ndarray:
        """Minimum corner of the box."""
        return self.centre - self.size / 2.0

    @property
    def upper(self) -> np.ndarray:
        """Maximum corner of the box."""
        return self.centre + self.size / 2.0

    def contains(self, coords: np.ndarray, tolerance: float = 0.0) -> np.ndarray:
        """Elementwise test of whether ``(n, 3)`` coordinates sit inside the box."""
        lo = self.lower - tolerance
        hi = self.upper + tolerance
        return np.all((coords >= lo) & (coords <= hi), axis=-1)


def read_pockets(path: Path) -> dict[int, Pocket]:
    """Read `pockets.csv` into ``{target_id: Pocket}``.

    The file uses British spelling for the centre columns (`centre_x` and so on);
    we accept the American spelling too in case the template ever changes.
    """
    pockets: dict[int, Pocket] = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            target_id = int(row["target_id"])

            def column(axis: str, row: dict[str, str] = row) -> float:
                for name in (f"centre_{axis}", f"center_{axis}"):
                    if name in row:
                        return float(row[name])
                raise KeyError(f"no centre_{axis} column in {path}")

            pockets[target_id] = Pocket(
                target_id=target_id,
                centre=np.array([column("x"), column("y"), column("z")], dtype=float),
                size=np.array(
                    [float(row["size_x"]), float(row["size_y"]), float(row["size_z"])],
                    dtype=float,
                ),
            )
    if not pockets:
        raise ValueError(f"{path} contained no pockets")
    return pockets
