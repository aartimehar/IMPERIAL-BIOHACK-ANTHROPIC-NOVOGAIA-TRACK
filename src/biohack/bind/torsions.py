"""Torsional flexibility: letting a docked conformer settle into the site.

Rigid-conformer docking places a shape; it cannot adjust one. That is a real
limit, and we measured it: redocking a cofactor with the crystal conformer puts
it back within 0.2 A, while the nearest RDKit conformer — only 1 A away in shape
— lands 7 A away, because in a tight site a small shape error is a clash that no
amount of rotating and sliding will relieve.

So after the rigid search places a conformer, we relax its rotatable bonds
against the same grid. This module provides the geometry for that: which bonds
turn, which atoms they carry with them, and which atom pairs have to be scored
against each other because their separation can change.

The construction is the standard torsion tree. Cutting every rotatable bond
splits the molecule into rigid fragments; the largest becomes the root, and each
cut bond becomes an edge carrying one subtree. Applying the angles in
breadth-first order means a bond's axis is already in its final position by the
time that bond turns.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from rdkit import Chem


def _heavy_degree(atom: Chem.Atom) -> int:
    """How many heavy atoms this one is bonded to."""
    return sum(1 for neighbour in atom.GetNeighbors() if neighbour.GetAtomicNum() > 1)


def _is_amide(begin: Chem.Atom, end: Chem.Atom) -> bool:
    """True for a C-N amide bond, which is planar and does not rotate freely."""
    for carbon, nitrogen in ((begin, end), (end, begin)):
        if carbon.GetSymbol() != "C" or nitrogen.GetSymbol() != "N":
            continue
        for bond in carbon.GetBonds():
            other = bond.GetOtherAtom(carbon)
            if bond.GetBondType() == Chem.BondType.DOUBLE and other.GetSymbol() in ("O", "S"):
                return True
    return False


def is_rotatable(bond: Chem.Bond) -> bool:
    """Whether a bond is one the docking is allowed to turn.

    Single, acyclic, not an amide, and with at least two heavy atoms on each
    side. That last condition drops terminal groups such as methyls and
    hydroxyls: they only move hydrogens, which the scoring function does not
    see, so they would be degrees of freedom with nothing on the end of them.
    This is the same set of "active torsions" AutoDock Vina searches over.
    """
    if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
        return False
    begin, end = bond.GetBeginAtom(), bond.GetEndAtom()
    if begin.GetAtomicNum() <= 1 or end.GetAtomicNum() <= 1:
        return False
    if _heavy_degree(begin) < 2 or _heavy_degree(end) < 2:
        return False
    return not _is_amide(begin, end)


# Vina scores ligand-internal pairs only when they are at least this many bonds
# apart; closer pairs are held at a fixed distance by the bonds themselves.
MIN_TOPOLOGICAL_SEPARATION = 4


@dataclass(frozen=True)
class TorsionTree:
    """The rotatable bonds of one molecule, and the atoms each one moves.

    Attributes:
        axis_origin: ``(k,)`` heavy-atom index on the fixed side of each bond.
        axis_tip: ``(k,)`` heavy-atom index on the moving side.
        moving: ``(k, n_atoms)`` bool; which atoms each torsion carries. Rows
            are in breadth-first order, so applying them in order is correct.
        pair_i, pair_j: internal atom pairs whose distance a torsion can change.
        pair_hydrophobic, pair_hbonding: the flags those pairs score with.
        pair_radius_sum: ``R_i + R_j`` for each pair, precomputed.
    """

    axis_origin: np.ndarray
    axis_tip: np.ndarray
    moving: np.ndarray
    pair_i: np.ndarray
    pair_j: np.ndarray
    pair_hydrophobic: np.ndarray
    pair_hbonding: np.ndarray
    pair_radius_sum: np.ndarray

    @property
    def n_torsions(self) -> int:
        return len(self.axis_origin)

    def apply(self, coords: np.ndarray, angles: np.ndarray) -> np.ndarray:
        """Turn each rotatable bond by its angle, in order.

        Args:
            coords: ``(n_atoms, 3)`` starting conformer.
            angles: ``(k,)`` rotations in radians.

        Returns:
            New ``(n_atoms, 3)`` coordinates. The input is not modified.
        """
        if self.n_torsions == 0:
            return coords
        out = coords.copy()
        for index in range(self.n_torsions):
            angle = float(angles[index])
            if angle == 0.0:
                continue
            origin = out[self.axis_origin[index]]
            axis = out[self.axis_tip[index]] - origin
            norm = np.linalg.norm(axis)
            if norm < 1e-9:  # degenerate geometry; nothing sensible to rotate about
                continue
            axis = axis / norm
            moving = self.moving[index]
            relative = out[moving] - origin
            # Rodrigues' rotation formula, applied to just the moving atoms.
            cos, sin = np.cos(angle), np.sin(angle)
            out[moving] = (
                relative * cos
                + np.cross(axis, relative) * sin
                + np.outer(relative @ axis, axis) * (1.0 - cos)
                + origin
            )
        return out


def build_torsion_tree(
    mol: Chem.Mol,
    heavy_indices: list[int],
    hydrophobic: np.ndarray,
    donor: np.ndarray,
    acceptor: np.ndarray,
    radius: np.ndarray,
) -> TorsionTree:
    """Work out which bonds turn, what they carry, and the internal pair list.

    Args:
        mol: the molecule, with explicit hydrogens.
        heavy_indices: molecule atom indices in the order the docking uses.
        hydrophobic, donor, acceptor, radius: the typing of those heavy atoms.

    Returns:
        A `TorsionTree`; an empty one if the molecule is rigid.
    """
    position_of = {index: position for position, index in enumerate(heavy_indices)}
    n = len(heavy_indices)

    rotatable: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if is_rotatable(bond) and begin in position_of and end in position_of:
            rotatable.append((position_of[begin], position_of[end]))

    # Heavy-atom adjacency, and the same graph with the rotatable bonds cut.
    neighbours: list[set[int]] = [set() for _ in range(n)]
    for bond in mol.GetBonds():
        begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if begin in position_of and end in position_of:
            neighbours[position_of[begin]].add(position_of[end])
            neighbours[position_of[end]].add(position_of[begin])

    cut = {frozenset(pair) for pair in rotatable}
    fragment_of = _label_fragments(neighbours, cut)

    axis_origin, axis_tip, moving = _order_torsions(rotatable, neighbours, cut, fragment_of, n)
    pairs = _internal_pairs(mol, heavy_indices, fragment_of)

    pair_i, pair_j = pairs
    return TorsionTree(
        axis_origin=np.asarray(axis_origin, dtype=np.intp),
        axis_tip=np.asarray(axis_tip, dtype=np.intp),
        moving=(
            np.asarray(moving, dtype=bool)
            if moving
            else np.zeros((0, n), dtype=bool)
        ),
        pair_i=pair_i,
        pair_j=pair_j,
        pair_hydrophobic=hydrophobic[pair_i] & hydrophobic[pair_j],
        pair_hbonding=(donor[pair_i] & acceptor[pair_j]) | (acceptor[pair_i] & donor[pair_j]),
        pair_radius_sum=radius[pair_i] + radius[pair_j],
    )


def _label_fragments(neighbours: list[set[int]], cut: set[frozenset[int]]) -> np.ndarray:
    """Assign each atom to a rigid fragment, the bonds that turn being removed."""
    n = len(neighbours)
    label = np.full(n, -1, dtype=int)
    next_label = 0
    for start in range(n):
        if label[start] >= 0:
            continue
        queue = deque([start])
        label[start] = next_label
        while queue:
            atom = queue.popleft()
            for other in neighbours[atom]:
                if label[other] < 0 and frozenset((atom, other)) not in cut:
                    label[other] = next_label
                    queue.append(other)
        next_label += 1
    return label


def _order_torsions(
    rotatable: list[tuple[int, int]],
    neighbours: list[set[int]],
    cut: set[frozenset[int]],
    fragment_of: np.ndarray,
    n: int,
) -> tuple[list[int], list[int], list[np.ndarray]]:
    """Root the tree at the biggest fragment and walk outwards.

    Returns the axis atoms and moving masks in breadth-first order, which is the
    order `TorsionTree.apply` relies on.
    """
    if not rotatable:
        return [], [], []

    by_fragment: dict[int, list[tuple[int, int]]] = {}
    for a, b in rotatable:
        by_fragment.setdefault(int(fragment_of[a]), []).append((a, b))
        by_fragment.setdefault(int(fragment_of[b]), []).append((b, a))

    axis_origin: list[int] = []
    axis_tip: list[int] = []
    moving: list[np.ndarray] = []

    # A molecule can arrive as several disconnected components -- a salt, a
    # co-crystal, any SMILES containing a dot. Rooting the walk at a single
    # fragment would silently freeze every other component, losing its torsions
    # from both the search and the entropy correction, so each component gets
    # its own root: its own largest fragment.
    fragments, sizes = np.unique(fragment_of, return_counts=True)
    size_of = dict(zip(fragments.tolist(), sizes.tolist(), strict=True))
    visited: set[int] = set()
    for root in sorted(size_of, key=lambda f: -size_of[f]):
        if root in visited:
            continue
        visited.add(root)
        queue = deque([root])
        while queue:
            fragment = queue.popleft()
            for origin, tip in by_fragment.get(fragment, []):
                child = int(fragment_of[tip])
                if child in visited:
                    continue
                visited.add(child)
                queue.append(child)
                axis_origin.append(origin)
                axis_tip.append(tip)
                moving.append(_subtree_mask(tip, origin, neighbours, n))
    return axis_origin, axis_tip, moving


def _subtree_mask(tip: int, origin: int, neighbours: list[set[int]], n: int) -> np.ndarray:
    """Every atom reachable from `tip` without going back through `origin`."""
    mask = np.zeros(n, dtype=bool)
    mask[tip] = True
    queue = deque([tip])
    while queue:
        atom = queue.popleft()
        for other in neighbours[atom]:
            if other != origin and not mask[other]:
                mask[other] = True
                queue.append(other)
    return mask


def _internal_pairs(
    mol: Chem.Mol, heavy_indices: list[int], fragment_of: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Atom pairs a torsion can move relative to each other.

    Pairs inside one rigid fragment are at a fixed distance and only add a
    constant, and pairs within three bonds of each other are held by the bonds
    themselves, so neither is scored.
    """
    topological = Chem.GetDistanceMatrix(mol)
    rows: list[int] = []
    columns: list[int] = []
    for i, atom_i in enumerate(heavy_indices):
        for j in range(i + 1, len(heavy_indices)):
            if fragment_of[i] == fragment_of[j]:
                continue
            if topological[atom_i, heavy_indices[j]] < MIN_TOPOLOGICAL_SEPARATION:
                continue
            rows.append(i)
            columns.append(j)
    return np.asarray(rows, dtype=np.intp), np.asarray(columns, dtype=np.intp)
