"""Searching for the best pose of a ligand in a docking box.

The search runs in two stages, because they do different jobs and cost very
different amounts.

**Stage 1, rigid.** RDKit's conformers are dropped into the box and searched
over position and orientation only — six variables, well conditioned, fast.
Each conformer gets its own Metropolis chain: perturb, fall into a local
minimum with L-BFGS-B, accept downhill always and uphill sometimes. This finds
roughly where and which way round the molecule sits.

**Stage 2, flexible.** The best few placements are then re-minimised with the
rotatable bonds free as well. This is what lets a conformer that is close to the
bound shape actually reach it: redocking a cofactor from its crystal conformer
recovers the pose to 0.2 A, but the nearest generated conformer, 1 A off in
shape, cannot get there rigidly because in a tight site 1 A of shape error is a
clash.

Both stages score against the same grid maps. The flexible stage adds Vina's
intramolecular term so the molecule cannot win by folding through itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from biohack.bind.chem import AtomTable
from biohack.bind.scoring import PAIR_CUTOFF, GridMaps, pair_energy
from biohack.bind.torsions import TorsionTree

# Step size for the finite-difference gradient, in angstrom and radians.
_FD_STEP = 1e-4


@dataclass(frozen=True)
class SearchSettings:
    """How hard to search. Every default is a speed/quality dial.

    Attributes:
        n_steps: Metropolis steps per conformer in the rigid stage, each
            ending in a local minimisation.
        n_refine: how many of the pool's best placements go on to refinement.
            0 skips refinement entirely.
        n_refine_steps: Metropolis steps during flexible refinement.
        temperature: acceptance temperature for uphill moves, in the scoring
            function's raw units (roughly kcal/mol).
        translation_sigma: standard deviation of a trial translation, angstrom.
        rotation_sigma: standard deviation of a trial rotation, radians.
        torsion_sigma: standard deviation of a trial torsion change, radians.
        soft_repulsion: how hard the steric wall is during the placement
            stage. Below 1 keeps a pose that is nearly right but clipping the
            protein in the running long enough for the flexible stage to relax
            it; the shortlist is then rescored at full strength.
        restart_probability: chance that a trial move is a fresh random
            placement rather than a nudge of the current one. A pure random
            walk explores a big box far too slowly for a large ligand; this is
            what AutoDock Vina gets from running several independent searches.
        steps_per_heavy_atom: the chain is lengthened for bigger molecules,
            which have more ways to be wrong. The budget is
            ``max(n_steps, steps_per_heavy_atom * heavy atoms)``.
        keep_per_conformer: how many distinct local minima each conformer
            contributes to the refinement shortlist. More than one matters:
            the placement stage scores with a softened wall, so its favourite
            basin is not always the right one, and refinement can only polish
            a basin it was handed.
        distinct_translation: how far apart two minima must be, in angstrom,
            to count as different places rather than the same one twice.
        distinct_rotation: how far apart two minima must be in orientation, in
            radians, to count as different. Both tests have to pass before two
            poses are called the same, because a flipped ligand in the same
            pocket is a genuinely different answer -- and is exactly the
            alternative a softened wall tends to mis-rank.
        max_minimiser_iterations: cap on L-BFGS-B iterations per minimisation.
        seed: fixed so a rerun reproduces the same poses and scores.
    """

    n_steps: int = 24
    n_refine: int = 3
    n_refine_steps: int = 6
    temperature: float = 1.0
    translation_sigma: float = 1.5
    rotation_sigma: float = 0.6
    torsion_sigma: float = 0.7
    soft_repulsion: float = 0.25
    restart_probability: float = 0.25
    keep_per_conformer: int = 3
    distinct_translation: float = 1.5
    distinct_rotation: float = 0.6
    steps_per_heavy_atom: float = 1.5
    max_minimiser_iterations: int = 60
    seed: int = 20261129


@dataclass(frozen=True)
class Pose:
    """The best pose found for one ligand in one box."""

    raw_energy: float
    """Receptor-ligand energy, before the rotatable-bond correction. Lower is
    better. This is the number the affinity is computed from, matching Vina's
    convention of reporting the intermolecular term."""
    internal_energy: float
    """The ligand's own strain under the same scoring function. Used to choose
    between poses, not reported as affinity."""
    conformer_index: int
    coords: np.ndarray
    """``(n_atoms, 3)`` heavy-atom positions in the receptor's frame."""
    torsion_angles: np.ndarray
    """How far each rotatable bond was turned from the stored conformer."""

    @property
    def total_energy(self) -> float:
        return self.raw_energy + self.internal_energy


class _Objective:
    """Energy of one conformer as a function of its pose parameters.

    Parameters are ``[tx, ty, tz, rx, ry, rz]`` and then one angle per
    rotatable bond if `flexible`: the centroid position, a rotation vector, and
    the torsions. The conformer is re-centred after the torsions are applied, so
    the translation always means "where the centroid is" and the parameters stay
    close to independent.
    """

    def __init__(
        self,
        grids: GridMaps,
        conformer: np.ndarray,
        type_indices: np.ndarray,
        tree: TorsionTree,
        flexible: bool,
        repulsion_weight: float = 1.0,
    ):
        self.grids = grids
        self.conformer = conformer
        self.type_indices = type_indices
        self.tree = tree
        self.n_angles = tree.n_torsions if flexible else 0
        self.repulsion_weight = repulsion_weight
        # When no torsion can move, the ligand's internal energy is a constant,
        # so it is computed once here instead of on every evaluation. It still
        # has to be *included*, or a pose from this objective cannot be
        # compared with one from a flexible objective that does include it.
        self._constant_internal = (
            self.internal_energy(conformer) if self.n_angles == 0 else 0.0
        )

    @property
    def n_parameters(self) -> int:
        return 6 + self.n_angles

    def _local(self, parameters: np.ndarray) -> np.ndarray:
        """The conformer with its torsions applied, centred on its centroid."""
        if self.n_angles == 0:
            return self.conformer
        turned = self.tree.apply(self.conformer, parameters[6:])
        return turned - turned.mean(axis=0)

    def coords(self, parameters: np.ndarray) -> np.ndarray:
        local = self._local(parameters)
        return Rotation.from_rotvec(parameters[3:6]).apply(local) + parameters[0:3]

    def internal_energy(self, local: np.ndarray) -> float:
        """Vina's intramolecular term: the ligand scored against itself.

        Only pairs a torsion can move relative to each other are counted, which
        is both correct — the rest is a constant — and much cheaper.
        """
        if len(self.tree.pair_i) == 0:
            return 0.0
        separation = np.linalg.norm(
            local[self.tree.pair_i] - local[self.tree.pair_j], axis=1
        )
        surface = separation - self.tree.pair_radius_sum
        inside = surface < PAIR_CUTOFF
        if not np.any(inside):
            return 0.0
        return float(
            pair_energy(
                surface[inside],
                self.tree.pair_hydrophobic[inside],
                self.tree.pair_hbonding[inside],
                self.repulsion_weight,
            ).sum()
        )

    def split_energy(self, parameters: np.ndarray) -> tuple[float, float]:
        """``(receptor energy, internal energy)`` for one set of parameters."""
        local = self._local(parameters)
        coords = Rotation.from_rotvec(parameters[3:6]).apply(local) + parameters[0:3]
        return (
            float(self.grids.score(coords, self.type_indices, self.repulsion_weight)),
            self.internal_energy(local),
        )

    def value_and_grad(self, parameters: np.ndarray) -> tuple[float, np.ndarray]:
        """Total energy and a forward-difference gradient, batched.

        The nudged poses are scored in one interpolation pass rather than one
        per parameter, which is most of the speed of this search.
        """
        size = self.n_parameters
        trial = parameters + np.vstack([np.zeros(size), np.eye(size) * _FD_STEP])
        locals_ = [self._local(row) for row in trial]
        batch = np.stack(
            [
                Rotation.from_rotvec(row[3:6]).apply(local) + row[0:3]
                for row, local in zip(trial, locals_, strict=True)
            ]
        )
        energies = self.grids.score(batch, self.type_indices, self.repulsion_weight)
        if self.n_angles:
            energies = energies + np.array([self.internal_energy(l) for l in locals_])
        else:
            energies = energies + self._constant_internal
        return float(energies[0]), (energies[1:] - energies[0]) / _FD_STEP


def _random_rotvec(rng: np.random.Generator) -> np.ndarray:
    """A uniformly random orientation, as a rotation vector.

    Normalising a four-dimensional Gaussian gives a quaternion drawn uniformly
    from the unit 3-sphere, which is a uniform rotation.
    """
    quaternion = rng.normal(size=4)
    quaternion /= np.linalg.norm(quaternion)
    return Rotation.from_quat(quaternion).as_rotvec()


def _minimise(
    objective: _Objective, start: np.ndarray, bounds: list[tuple[float, float]], max_iter: int
) -> tuple[float, np.ndarray]:
    """Drop a pose into the nearest local minimum."""
    result = minimize(
        objective.value_and_grad,
        start,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": max_iter, "ftol": 1e-7, "gtol": 1e-5},
    )
    return float(result.fun), np.asarray(result.x, dtype=float)


def _bounds(grids: GridMaps, n_angles: int) -> list[tuple[float, float]]:
    """The centroid is confined to the box; angles are unconstrained.

    Individual atoms may poke outside the box during the search and pay the
    out-of-box penalty for it. The caller checks the final pose properly.
    """
    pocket = grids.pocket
    # Torsions are left unbounded. The parameter space is a circle and the
    # scoring is periodic in it, so bounding at +/-pi puts an artificial wall
    # exactly where a torsion needing to swing 180 degrees has to cross, and
    # L-BFGS-B simply stops against it.
    return (
        [(float(low), float(high)) for low, high in zip(pocket.lower, pocket.upper, strict=True)]
        + [(-np.pi, np.pi)] * 3
        + [(None, None)] * n_angles
    )


def dock_conformers(
    conformers: np.ndarray,
    atoms: AtomTable,
    grids: GridMaps,
    tree: TorsionTree | None = None,
    settings: SearchSettings | None = None,
) -> Pose:
    """Search every conformer in the box and return the single best pose.

    Args:
        conformers: ``(n_conf, n_atoms, 3)`` centred conformers.
        atoms: typing for those atoms, used to pick grid maps.
        grids: the receptor's precomputed energy field.
        tree: the molecule's rotatable bonds. Without one the search stays
            rigid, which is what the cofactor validation uses.
        settings: search effort; the defaults if omitted.

    Returns:
        The best `Pose` found, judged on receptor energy plus ligand strain at
        the full, unsoftened scoring function.
    """
    settings = settings or SearchSettings()
    if tree is None:
        tree = _rigid_tree(conformers.shape[1])
    type_indices = grids.indices_for(atoms)

    pool = _rigid_stage(conformers, type_indices, grids, tree, settings)
    best = min(pool, key=lambda item: item[0])

    if settings.n_refine > 0:
        # Always refine, even for a molecule with nothing to turn: the
        # placement search only moves the molecule as a whole, so this is the
        # only chance a pose gets to adjust itself to the site.
        refined = _refine_stage(
            sorted(pool, key=lambda item: item[0])[: settings.n_refine],
            conformers,
            type_indices,
            grids,
            tree,
            settings,
        )
        if refined is not None and refined[0] < best[0]:
            best = refined

    _, conformer_index, parameters = best
    objective = _Objective(
        grids, conformers[conformer_index], type_indices, tree, flexible=len(parameters) > 6
    )
    receptor_energy, internal = objective.split_energy(parameters)
    return Pose(
        raw_energy=receptor_energy,
        internal_energy=internal,
        conformer_index=conformer_index,
        coords=objective.coords(parameters),
        torsion_angles=parameters[6:].copy(),
    )


def _rigid_tree(n_atoms: int) -> TorsionTree:
    """A torsion tree with nothing in it, for the rigid-only path."""
    empty = np.zeros(0, dtype=np.intp)
    return TorsionTree(
        axis_origin=empty,
        axis_tip=empty,
        moving=np.zeros((0, n_atoms), dtype=bool),
        pair_i=empty,
        pair_j=empty,
        pair_hydrophobic=np.zeros(0, dtype=bool),
        pair_hbonding=np.zeros(0, dtype=bool),
        pair_radius_sum=np.zeros(0),
    )


def _rigid_stage(
    conformers: np.ndarray,
    type_indices: np.ndarray,
    grids: GridMaps,
    tree: TorsionTree,
    settings: SearchSettings,
) -> list[tuple[float, int, np.ndarray]]:
    """Place every conformer, rigidly, over position and orientation.

    Returns several `(energy, conformer index, parameters)` per conformer: its
    best few *distinct* local minima, not just its best one, because the best
    one is not reliably the right one and refinement can only polish a basin it
    was handed. Energies are on the real scale and include ligand strain.
    """
    pocket = grids.pocket
    bounds = _bounds(grids, 0)
    placements: list[tuple[float, int, np.ndarray]] = []
    n_steps = max(
        settings.n_steps,
        int(settings.steps_per_heavy_atom * conformers.shape[1]),
    )

    for conformer_index, conformer in enumerate(conformers):
        # Seeding per conformer rather than once keeps each conformer's search
        # independent of how many came before it, so results do not shift when
        # the conformer count changes.
        rng = np.random.default_rng([settings.seed, conformer_index])
        soft = _Objective(
            grids,
            conformer,
            type_indices,
            tree,
            flexible=False,
            repulsion_weight=settings.soft_repulsion,
        )
        hard = _Objective(grids, conformer, type_indices, tree, flexible=False)

        def settle(start: np.ndarray) -> tuple[float, np.ndarray]:
            """Relax a trial pose two ways and keep whichever is really better.

            Straight down the real energy surface is the honest route and is
            usually right. Going via the softened wall first lets a pose that
            is nearly right but overlapping slide into place instead of being
            bounced off it.

            Neither route wins on its own. Softening everything buries the
            ligand in the protein, where the soft surface has its minima, and
            our large validation case drops from -26.9 to -9.7. Never softening
            loses the clashing-but-nearly-right poses, which is what the other
            case needs. Both are cheap next to a wasted Monte Carlo step, and
            the comparison is made on the real function, so taking the better
            of the two cannot be worse than either.
            """
            direct = _minimise(hard, start, bounds, settings.max_minimiser_iterations)
            _, relaxed = _minimise(soft, start, bounds, settings.max_minimiser_iterations)
            via_soft = _minimise(hard, relaxed, bounds, settings.max_minimiser_iterations)
            return min(direct, via_soft, key=lambda item: item[0])

        current = np.concatenate([rng.uniform(pocket.lower, pocket.upper), _random_rotvec(rng)])
        current_energy, current = settle(current)
        minima: list[tuple[float, np.ndarray]] = []
        _remember(minima, current_energy, current, settings)

        for _ in range(n_steps):
            if rng.random() < settings.restart_probability:
                # Jump somewhere else entirely. Without this the chain crawls,
                # and a large ligand never finds the far side of the box.
                trial = np.concatenate(
                    [rng.uniform(pocket.lower, pocket.upper), _random_rotvec(rng)]
                )
            else:
                trial = current.copy()
                trial[0:3] = np.clip(
                    trial[0:3] + rng.normal(0.0, settings.translation_sigma, 3),
                    pocket.lower,
                    pocket.upper,
                )
                trial[3:6] = (
                    Rotation.from_rotvec(rng.normal(0.0, settings.rotation_sigma, 3))
                    * Rotation.from_rotvec(trial[3:6])
                ).as_rotvec()

            energy, parameters = settle(trial)
            delta = energy - current_energy
            if delta < 0 or rng.random() < np.exp(-min(delta, 700.0) / settings.temperature):
                current_energy, current = energy, parameters
            _remember(minima, energy, parameters, settings)

        # The rigid stage cannot vary the ligand's strain, but conformers
        # differ in it, so it belongs in the comparison between them. The
        # objective already includes it as a constant.
        placements += [
            (energy, conformer_index, parameters) for energy, parameters in minima
        ]

    return placements


def _remember(
    minima: list[tuple[float, np.ndarray]],
    energy: float,
    parameters: np.ndarray,
    settings: SearchSettings,
) -> None:
    """Keep a conformer's best few distinct minima, in place.

    Two placements count as the same when their centroids are close; the better
    of the pair is kept. Without that the list fills up with one basin found
    over and over, which is exactly what a Metropolis chain does.
    """
    for index, (seen_energy, seen_parameters) in enumerate(minima):
        same_place = (
            np.linalg.norm(seen_parameters[0:3] - parameters[0:3])
            < settings.distinct_translation
        )
        if not same_place:
            continue
        turn = Rotation.from_rotvec(parameters[3:6]) * Rotation.from_rotvec(
            seen_parameters[3:6]
        ).inv()
        if np.linalg.norm(turn.as_rotvec()) >= settings.distinct_rotation:
            continue  # same spot, different way round: a different answer
        if energy < seen_energy:
            minima[index] = (energy, parameters)
            minima.sort(key=lambda item: item[0])
        return
    minima.append((energy, parameters))
    minima.sort(key=lambda item: item[0])
    del minima[settings.keep_per_conformer :]


def _refine_stage(
    placements: list[tuple[float, int, np.ndarray]],
    conformers: np.ndarray,
    type_indices: np.ndarray,
    grids: GridMaps,
    tree: TorsionTree,
    settings: SearchSettings,
) -> tuple[float, int, np.ndarray] | None:
    """Relax the best placements at full repulsion, torsions free if there are any.

    This is where the softening is paid back. A placement that was allowed to
    clip the protein either settles out of the clash here or loses to one that
    never clashed.
    """
    pocket = grids.pocket
    flexible = tree.n_torsions > 0
    n_angles = tree.n_torsions if flexible else 0
    bounds = _bounds(grids, n_angles)
    best: tuple[float, int, np.ndarray] | None = None

    for rank, (_, conformer_index, rigid_parameters) in enumerate(placements):
        rng = np.random.default_rng([settings.seed, conformer_index, rank, 1])
        objective = _Objective(
            grids, conformers[conformer_index], type_indices, tree, flexible=flexible
        )
        current = np.concatenate([rigid_parameters, np.zeros(n_angles)])
        current_energy, current = _minimise(
            objective, current, bounds, settings.max_minimiser_iterations
        )
        if best is None or current_energy < best[0]:
            best = (current_energy, conformer_index, current)

        for _ in range(settings.n_refine_steps):
            trial = current.copy()
            trial[0:3] = np.clip(
                trial[0:3] + rng.normal(0.0, settings.translation_sigma / 2.0, 3),
                pocket.lower,
                pocket.upper,
            )
            trial[3:6] = (
                Rotation.from_rotvec(rng.normal(0.0, settings.rotation_sigma / 2.0, 3))
                * Rotation.from_rotvec(trial[3:6])
            ).as_rotvec()
            if n_angles:
                trial[6:] = trial[6:] + rng.normal(0.0, settings.torsion_sigma, n_angles)

            energy, parameters = _minimise(
                objective, trial, bounds, settings.max_minimiser_iterations
            )
            delta = energy - current_energy
            if delta < 0 or rng.random() < np.exp(-min(delta, 700.0) / settings.temperature):
                current_energy, current = energy, parameters
            if energy < best[0]:
                best = (energy, conformer_index, parameters)

    return best
