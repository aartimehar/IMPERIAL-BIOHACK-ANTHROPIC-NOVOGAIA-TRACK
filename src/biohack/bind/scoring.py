"""The AutoDock Vina scoring function, re-implemented in NumPy on a grid.

Vina's empirical free-energy function is a sum of five pairwise terms over
heavy-atom pairs, each a function of the *surface* distance
``s = r_ij - R_i - R_j``:

===============  =========================================  ==========
term             shape                                      weight
===============  =========================================  ==========
gauss1           ``exp(-(s/0.5)^2)``                         -0.035579
gauss2           ``exp(-((s-3)/2)^2)``                       -0.005156
repulsion        ``s^2`` for ``s < 0``, else 0                0.840245
hydrophobic      1 below 0.5 A, 0 above 1.5, linear between  -0.035069
hydrogen bond    1 below -0.7 A, 0 above 0, linear between   -0.587439
===============  =========================================  ==========

The hydrophobic term only applies when both atoms are hydrophobic, and the
hydrogen-bond term only when the pair is donor-acceptor complementary. The sum
is divided by ``1 + 0.058460 * N_rot`` to penalise flexible molecules for the
entropy they give up on binding.

Because the receptor is rigid, everything it contributes can be precomputed on a
grid once per target: one map per distinct ligand atom type, holding the energy
a single atom of that type would feel at that point. Scoring a pose is then a
trilinear interpolation per ligand atom, which is what makes searching thousands
of poses per molecule affordable in Python.

The repulsion term is kept on its own set of maps rather than folded in with the
rest. That lets the search soften it on demand. The reason is a failure we
measured: placed in its crystal pose, a generated conformer 1 A off the bound
shape scores -0.7 because it clips the protein, and is discarded long before
anything gets a chance to relax it — yet relaxing it reaches -11.3 without
moving. Turning the repulsion down while placing, and back up while refining,
keeps such poses alive long enough to be given that chance.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from biohack.bind.chem import (
    AtomTable,
    W_GAUSS1,
    W_GAUSS2,
    W_HBOND,
    W_HYDROPHOBIC,
    W_REPULSION,
    W_ROT,
)
from biohack.bind.pockets import Pocket

# Surface-distance cutoff. Vina uses 8 A; past about 7 A only the broad gauss2
# tail survives and it contributes under a thousandth of a kcal/mol per pair, so
# trimming it here buys a large constant factor on grid construction.
PAIR_CUTOFF = 7.0

# Energy charged per angstrom-squared that an atom strays outside the box. Steep
# enough to keep poses in the box, smooth enough for the optimiser to follow.
OUT_OF_BOX_PENALTY = 10.0

TypeKey = tuple[float, bool, bool, bool]


def pair_terms(
    surface_distance: np.ndarray,
    both_hydrophobic: np.ndarray | bool,
    hbonding: np.ndarray | bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Vina's pairwise energy, split into its attractive and repulsive halves.

    Args:
        surface_distance: ``r_ij - R_i - R_j``, in angstrom.
        both_hydrophobic: whether the hydrophobic term applies to each pair.
        hbonding: whether the pair is donor-acceptor complementary.

    Returns:
        ``(attractive, repulsive)``, both weighted, in Vina's internal units.
        Their sum is the full pairwise energy.
    """
    s = surface_distance
    attractive = W_GAUSS1 * np.exp(-((s / 0.5) ** 2))
    attractive = attractive + W_GAUSS2 * np.exp(-(((s - 3.0) / 2.0) ** 2))
    attractive = attractive + W_HYDROPHOBIC * np.clip(1.5 - s, 0.0, 1.0) * both_hydrophobic
    attractive = attractive + W_HBOND * np.clip(-s / 0.7, 0.0, 1.0) * hbonding

    repulsive = W_REPULSION * np.where(s < 0.0, s * s, 0.0)
    return attractive, repulsive


def pair_energy(
    surface_distance: np.ndarray,
    both_hydrophobic: np.ndarray | bool,
    hbonding: np.ndarray | bool,
    repulsion_weight: float = 1.0,
) -> np.ndarray:
    """Vina's full pairwise energy; see `pair_terms` for the arguments."""
    attractive, repulsive = pair_terms(surface_distance, both_hydrophobic, hbonding)
    return attractive + repulsion_weight * repulsive


# eq=False: the fields are ndarrays, so a generated __eq__ would raise
# "truth value of an array is ambiguous" and __hash__ would refuse outright.
@dataclass(frozen=True, eq=False)
class GridMaps:
    """Precomputed receptor energy, one map per ligand atom type.

    Attributes:
        origin: coordinate of grid node ``(0, 0, 0)``.
        spacing: node separation in angstrom.
        attractive: ``(n_types, nx, ny, nz)`` gaussian, hydrophobic and
            hydrogen-bond energy.
        repulsive: ``(n_types, nx, ny, nz)`` steric repulsion, kept apart so
            the search can soften it.
        type_index: maps a ligand atom's type key to its row of the maps.
        pocket: the box these maps cover.
    """

    origin: np.ndarray
    spacing: float
    attractive: np.ndarray
    repulsive: np.ndarray
    type_index: dict[TypeKey, int]
    pocket: Pocket
    _blended: dict[float, np.ndarray] = field(default_factory=dict, repr=False, compare=False)
    """Cache of `attractive + weight * repulsive`, one entry per weight used.

    Blending before interpolation rather than after halves the number of
    gathers, and the search only ever asks for two weights, so caching them
    costs one extra copy of the maps and saves an allocation on every single
    pose evaluation.
    """

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.attractive.shape[1:]  # type: ignore[return-value]

    def indices_for(self, atoms: AtomTable) -> np.ndarray:
        """Row of the maps to use for each atom of a ligand."""
        try:
            return np.array([self.type_index[key] for key in atoms.type_keys()], dtype=np.intp)
        except KeyError as error:  # pragma: no cover - guarded by build_grid_maps
            raise KeyError(f"no grid map for ligand atom type {error.args[0]}") from error

    def blended(self, repulsion_weight: float) -> np.ndarray:
        """The two map stacks combined at a given repulsion weight."""
        weight = float(repulsion_weight)
        if weight not in self._blended:
            self._blended[weight] = self.attractive + weight * self.repulsive
        return self._blended[weight]

    def score(
        self,
        coords: np.ndarray,
        type_indices: np.ndarray,
        repulsion_weight: float = 1.0,
    ) -> np.ndarray:
        """Interpolate the receptor energy of one or more poses.

        Args:
            coords: ``(n_atoms, 3)`` or ``(n_poses, n_atoms, 3)`` coordinates in
                the receptor's frame.
            type_indices: ``(n_atoms,)`` rows of the maps, from `indices_for`.
            repulsion_weight: 1.0 gives Vina's energy. Below 1 softens the
                steric wall, which the placement stage uses so a nearly-right
                pose is not thrown away for clipping the protein.

        Returns:
            A scalar array, or ``(n_poses,)`` for a batch: the summed receptor
            energy plus the out-of-box penalty.
        """
        single = coords.ndim == 2
        batch = coords[None] if single else coords

        fractional = (batch - self.origin) / self.spacing
        nx, ny, nz = self.shape
        last_node = np.array([nx - 1, ny - 1, nz - 1], dtype=float)

        # Two different clamps, and conflating them is a bug worth naming: the
        # *position* may run all the way to the last node, while the *base
        # index* has to stop one short so that `base + 1` is still a node. Using
        # the index limit for both leaves the outermost cell unreachable and
        # charges an out-of-box penalty for being inside the box.
        inside = np.clip(fractional, 0.0, last_node)
        overshoot = (fractional - inside) * self.spacing
        penalty = OUT_OF_BOX_PENALTY * np.sum(overshoot**2, axis=(1, 2))

        # `frac` legitimately reaches 1.0 in the topmost cell, which is what
        # lets the interpolation reach the last node.
        base = np.clip(np.floor(inside), 0.0, last_node - 1).astype(np.intp)
        frac = inside - base
        i, j, k = base[..., 0], base[..., 1], base[..., 2]
        u, v, w = frac[..., 0], frac[..., 1], frac[..., 2]

        t = np.broadcast_to(type_indices, i.shape)
        corner = self.blended(repulsion_weight)
        c00 = corner[t, i, j, k] * (1 - u) + corner[t, i + 1, j, k] * u
        c01 = corner[t, i, j, k + 1] * (1 - u) + corner[t, i + 1, j, k + 1] * u
        c10 = corner[t, i, j + 1, k] * (1 - u) + corner[t, i + 1, j + 1, k] * u
        c11 = corner[t, i, j + 1, k + 1] * (1 - u) + corner[t, i + 1, j + 1, k + 1] * u
        c0 = c00 * (1 - v) + c10 * v
        c1 = c01 * (1 - v) + c11 * v
        energy = np.sum(c0 * (1 - w) + c1 * w, axis=1) + penalty

        return energy[0] if single else energy


def affinity(raw_energy: float, n_rotatable_bonds: int) -> float:
    """Vina's reported affinity in kcal/mol: the raw sum, entropy-corrected."""
    return float(raw_energy / (1.0 + W_ROT * n_rotatable_bonds))


def build_grid_maps(
    receptor_atoms: AtomTable,
    pocket: Pocket,
    ligand_type_keys: set[TypeKey],
    spacing: float = 0.4,
    chunk_size: int = 4096,
) -> GridMaps:
    """Precompute the receptor's energy field over a docking box.

    One map is built per distinct ligand atom type, because the surface distance
    and the hydrophobic / hydrogen-bond rules all depend on which type the
    ligand atom is. Work is proportional to the number of (grid node, nearby
    receptor atom) pairs, so we only consider receptor atoms that can reach the
    box at all.

    Args:
        receptor_atoms: typed receptor heavy atoms.
        pocket: the box to cover.
        ligand_type_keys: every atom type that will be docked here.
        spacing: grid node separation. 0.4 A is a shade coarser than AutoDock's
            0.375 A default and costs about a fifth of the memory.
        chunk_size: grid nodes processed per neighbour query; purely a
            memory/speed dial.

    Returns:
        The maps, ready for `GridMaps.score`. The attractive and repulsive
        halves are returned separately so the repulsion can be softened.
    """
    counts = np.maximum(np.ceil(pocket.size / spacing).astype(int) + 1, 4)
    origin = pocket.centre - (counts - 1) * spacing / 2.0
    axes = [origin[axis] + np.arange(counts[axis]) * spacing for axis in range(3)]
    nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    ordered_keys = sorted(ligand_type_keys)
    type_index = {key: position for position, key in enumerate(ordered_keys)}
    attractive = np.zeros((len(ordered_keys), len(nodes)), dtype=np.float32)
    repulsive = np.zeros((len(ordered_keys), len(nodes)), dtype=np.float32)

    # Only receptor atoms that can reach into the box matter.
    max_ligand_radius = max((key[0] for key in ordered_keys), default=2.2)
    reach = PAIR_CUTOFF + max_ligand_radius + float(receptor_atoms.radius.max())
    lower, upper = pocket.lower - reach, pocket.upper + reach
    near = np.all((receptor_atoms.coords >= lower) & (receptor_atoms.coords <= upper), axis=1)
    coords = receptor_atoms.coords[near]
    radius = receptor_atoms.radius[near]
    hydrophobic = receptor_atoms.hydrophobic[near]
    donor = receptor_atoms.donor[near]
    acceptor = receptor_atoms.acceptor[near]
    if len(coords) == 0:
        raise ValueError(f"no receptor atoms within reach of the box for target {pocket.target_id}")

    tree = cKDTree(coords)
    for start in range(0, len(nodes), chunk_size):
        chunk = nodes[start : start + chunk_size]
        # sparse_distance_matrix does the neighbour search and the distances in
        # one C-level pass, which matters: this is the inner loop of the build.
        pairs = cKDTree(chunk).sparse_distance_matrix(tree, reach, output_type="ndarray")
        if len(pairs) == 0:
            continue
        node_ids = pairs["i"].astype(np.intp)
        atom_ids = pairs["j"].astype(np.intp)
        distance = pairs["v"]
        receptor_radius = radius[atom_ids]

        for key, row in type_index.items():
            ligand_radius, ligand_hydrophobic, ligand_donor, ligand_acceptor = key
            surface = distance - ligand_radius - receptor_radius
            inside = surface < PAIR_CUTOFF
            if not np.any(inside):
                continue
            both_hydrophobic = (
                hydrophobic[atom_ids[inside]] if ligand_hydrophobic else False
            )
            if ligand_donor and ligand_acceptor:
                hbonding = acceptor[atom_ids[inside]] | donor[atom_ids[inside]]
            elif ligand_donor:
                hbonding = acceptor[atom_ids[inside]]
            elif ligand_acceptor:
                hbonding = donor[atom_ids[inside]]
            else:
                hbonding = False
            attraction, repulsion = pair_terms(surface[inside], both_hydrophobic, hbonding)
            np.add.at(attractive[row], node_ids[inside] + start, attraction)
            np.add.at(repulsive[row], node_ids[inside] + start, repulsion)

    shape = (len(ordered_keys), *counts)
    return GridMaps(
        origin=origin,
        spacing=spacing,
        attractive=attractive.reshape(shape),
        repulsive=repulsive.reshape(shape),
        type_index=type_index,
        pocket=pocket,
    )
