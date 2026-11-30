"""Tests for the docking pipeline.

Nothing here reads `data/`, so the suite runs on a clean checkout. The important
one is `test_grid_matches_direct_sum`: the grid maps are an optimisation, and
this checks they agree with evaluating the scoring function pair by pair.
"""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from biohack.bind.chem import (
    AtomTable,
    XS_RADII,
    W_GAUSS1,
    W_GAUSS2,
    W_HBOND,
    W_HYDROPHOBIC,
    W_REPULSION,
    canonical_type_keys,
    xs_radius,
)
from biohack.bind.ligand import (
    DOCKABLE_ELEMENTS,
    LigandError,
    LigandFilter,
    prepare_ligand,
)
from biohack.bind.pockets import Pocket, read_pockets
from biohack.bind.report import (
    MAX_GUESSES_PER_TARGET,
    Molecule,
    choose_guesses,
    read_structures,
    sanity_check,
    score_matrix,
    write_targets_csv,
)
from biohack.bind.scoring import build_grid_maps, pair_energy


def _atoms(coords, radius, hydrophobic, donor, acceptor) -> AtomTable:
    return AtomTable(
        coords=np.asarray(coords, dtype=float),
        radius=np.asarray(radius, dtype=float),
        hydrophobic=np.asarray(hydrophobic, dtype=bool),
        donor=np.asarray(donor, dtype=bool),
        acceptor=np.asarray(acceptor, dtype=bool),
    )


class TestScoringFunction:
    def test_terms_at_contact(self):
        """At zero surface distance only the two gaussians contribute."""
        value = float(pair_energy(np.array([0.0]), False, False)[0])
        assert value == pytest.approx(W_GAUSS1 + W_GAUSS2 * math.exp(-2.25), rel=1e-9)

    def test_repulsion_only_on_overlap(self):
        """Repulsion is zero until the atoms interpenetrate, then quadratic."""
        assert float(pair_energy(np.array([0.1]), False, False)[0]) > float(
            pair_energy(np.array([-0.1]), False, False)[0]
        ) - W_REPULSION * 0.01 - 1.0
        overlap = float(pair_energy(np.array([-1.0]), False, False)[0])
        touching = float(pair_energy(np.array([0.0]), False, False)[0])
        assert overlap - touching > 0.5 * W_REPULSION

    def test_hydrophobic_only_between_hydrophobic_atoms(self):
        polar = float(pair_energy(np.array([0.3]), False, False)[0])
        greasy = float(pair_energy(np.array([0.3]), True, False)[0])
        assert greasy - polar == pytest.approx(W_HYDROPHOBIC, rel=1e-9)

    def test_hydrophobic_fades_out_by_1_5_angstrom(self):
        assert pair_energy(np.array([1.6]), True, False) == pytest.approx(
            pair_energy(np.array([1.6]), False, False)
        )

    def test_hbond_needs_complementarity_and_closeness(self):
        plain = float(pair_energy(np.array([-0.8]), False, False)[0])
        bonded = float(pair_energy(np.array([-0.8]), False, True)[0])
        assert bonded - plain == pytest.approx(W_HBOND, rel=1e-9)
        # Beyond contact there is no hydrogen bond left to make.
        assert pair_energy(np.array([0.2]), False, True) == pytest.approx(
            pair_energy(np.array([0.2]), False, False)
        )

    def test_attraction_decays_with_distance(self):
        distances = np.array([0.0, 1.0, 2.0, 4.0, 6.0])
        energies = pair_energy(distances, False, False)
        assert np.all(energies < 0)
        assert energies[-1] > energies[0]


class TestGridMaps:
    """The grid is an approximation; these pin down how good it has to be."""

    @staticmethod
    def _tiny_receptor() -> AtomTable:
        rng = np.random.default_rng(7)
        coords = rng.uniform(-6.0, 6.0, size=(40, 3))
        return _atoms(
            coords,
            radius=rng.choice([1.7, 1.8, 1.9, 2.0], size=40),
            hydrophobic=rng.random(40) < 0.4,
            donor=rng.random(40) < 0.25,
            acceptor=rng.random(40) < 0.35,
        )

    @staticmethod
    def _direct_energy(receptor: AtomTable, point: np.ndarray, key) -> float:
        ligand_radius, hydrophobic, donor, acceptor = key
        distance = np.linalg.norm(receptor.coords - point, axis=1)
        surface = distance - ligand_radius - receptor.radius
        both_hydrophobic = receptor.hydrophobic if hydrophobic else np.zeros(len(receptor), bool)
        if donor and acceptor:
            hbonding = receptor.donor | receptor.acceptor
        elif donor:
            hbonding = receptor.acceptor
        elif acceptor:
            hbonding = receptor.donor
        else:
            hbonding = np.zeros(len(receptor), bool)
        inside = surface < 7.0
        return float(
            pair_energy(surface[inside], both_hydrophobic[inside], hbonding[inside]).sum()
        )

    def test_grid_matches_direct_sum(self):
        """Interpolated energies agree with the pairwise sum they stand in for.

        The tolerance is split because the error is not uniform: away from a
        clash the surface is gentle and the grid is accurate to a few
        hundredths, while inside one it is near-vertical and only the sign
        matters, since such a pose is thrown away regardless. The two are
        combined with `max` rather than a hard switch, so that a point just
        over the threshold is not held to a tighter bound than one just under.

        Every type is checked, not a sample of them: the list is short, and
        picking a few by position silently tests something else the moment a
        type is added to it. Each type draws its own probes, so adding one
        cannot change where another is measured.

        The bounds are measured rather than guessed: at this spacing the
        worst error over every type is 0.086 away from a clash and 3.1%
        inside one.
        """
        receptor = self._tiny_receptor()
        pocket = Pocket(1, np.zeros(3), np.full(3, 10.0))
        keys = canonical_type_keys()
        grids = build_grid_maps(receptor, pocket, set(keys), spacing=0.25)

        for index, key in enumerate(keys):
            rng = np.random.default_rng([11, index])
            probes = rng.uniform(-4.0, 4.0, size=(25, 3))
            atoms = _atoms(
                probes,
                radius=np.full(25, key[0]),
                hydrophobic=np.full(25, key[1]),
                donor=np.full(25, key[2]),
                acceptor=np.full(25, key[3]),
            )
            indices = grids.indices_for(atoms)
            for probe, index in zip(probes, indices, strict=True):
                interpolated = float(
                    grids.score(probe[None, :], np.array([index], dtype=np.intp))
                )
                exact = self._direct_energy(receptor, probe, key)
                tolerance = max(0.10, 0.05 * abs(exact))
                assert interpolated == pytest.approx(exact, abs=tolerance), key

    def test_interpolation_error_falls_as_the_grid_is_refined(self):
        """Halving the spacing should quarter the error: trilinear convergence.

        This is the check that the maps hold what we think they hold. A map
        built with the wrong radius or the wrong flags would be wrong by a
        roughly constant amount at every resolution, and would sail through a
        plain tolerance test on a single grid.
        """
        receptor = self._tiny_receptor()
        pocket = Pocket(1, np.zeros(3), np.full(3, 8.0))
        key = canonical_type_keys()[0]
        rng = np.random.default_rng(23)
        probes = rng.uniform(-3.0, 3.0, size=(60, 3))
        exact = np.array([self._direct_energy(receptor, probe, key) for probe in probes])
        gentle = exact < 0.5  # ignore clashes, where the surface is vertical

        errors = []
        for spacing in (0.4, 0.2):
            grids = build_grid_maps(receptor, pocket, {key}, spacing=spacing)
            index = np.array([grids.type_index[key]], dtype=np.intp)
            interpolated = np.array(
                [float(grids.score(probe[None, :], index)) for probe in probes]
            )
            errors.append(float(np.abs(interpolated - exact)[gentle].mean()))

        assert errors[1] < errors[0] / 3.0

    def test_out_of_box_atoms_are_penalised(self):
        receptor = self._tiny_receptor()
        pocket = Pocket(1, np.zeros(3), np.full(3, 10.0))
        grids = build_grid_maps(receptor, pocket, set(canonical_type_keys()), spacing=0.4)
        indices = np.array([grids.type_index[canonical_type_keys()[0]]], dtype=np.intp)
        far = grids.score(np.array([[40.0, 0.0, 0.0]]), indices)
        assert far > 100.0

    def test_softening_only_discounts_clashes(self):
        """A soft repulsion must forgive overlap and change nothing else."""
        receptor = self._tiny_receptor()
        pocket = Pocket(1, np.zeros(3), np.full(3, 10.0))
        keys = canonical_type_keys()
        grids = build_grid_maps(receptor, pocket, set(keys), spacing=0.3)
        index = np.array([grids.type_index[keys[0]]], dtype=np.intp)

        rng = np.random.default_rng(31)
        probes = rng.uniform(-4.0, 4.0, size=(80, 3))
        hard = np.array([float(grids.score(p[None, :], index, 1.0)) for p in probes])
        soft = np.array([float(grids.score(p[None, :], index, 0.25)) for p in probes])

        clashing = hard > 1.0
        assert clashing.any(), "the probe set needs at least one clash to be a test"
        assert np.all(soft[clashing] < hard[clashing])
        # Away from a clash there is no repulsion to discount.
        assert np.allclose(soft[hard < -0.2], hard[hard < -0.2], atol=1e-5)

    def test_attractive_and_repulsive_halves_sum_to_the_whole(self):
        from biohack.bind.scoring import pair_terms

        distances = np.array([-1.0, -0.3, 0.0, 0.5, 2.0, 5.0])
        attractive, repulsive = pair_terms(distances, True, True)
        assert attractive + repulsive == pytest.approx(pair_energy(distances, True, True))
        assert np.all(repulsive[distances >= 0] == 0.0)
        assert np.all(repulsive[distances < 0] > 0.0)

    def test_batch_scoring_matches_single(self):
        receptor = self._tiny_receptor()
        pocket = Pocket(1, np.zeros(3), np.full(3, 10.0))
        grids = build_grid_maps(receptor, pocket, set(canonical_type_keys()), spacing=0.4)
        rng = np.random.default_rng(3)
        poses = rng.uniform(-3.0, 3.0, size=(4, 6, 3))
        indices = np.full(6, grids.type_index[canonical_type_keys()[0]], dtype=np.intp)
        batched = grids.score(poses, indices)
        singly = [float(grids.score(pose, indices)) for pose in poses]
        assert batched == pytest.approx(singly)


class TestPocket:
    def test_contains_respects_the_box_edges(self):
        pocket = Pocket(1, np.array([1.0, 2.0, 3.0]), np.array([4.0, 4.0, 4.0]))
        points = np.array([[1.0, 2.0, 3.0], [3.0, 4.0, 5.0], [3.1, 2.0, 3.0]])
        assert pocket.contains(points).tolist() == [True, True, False]
        assert pocket.contains(points, tolerance=0.5).tolist() == [True, True, True]

    def test_read_pockets(self, tmp_path):
        path = tmp_path / "pockets.csv"
        path.write_text(
            "target_id,centre_x,centre_y,centre_z,size_x,size_y,size_z\n1,1,2,3,10,11,12\n"
        )
        pockets = read_pockets(path)
        assert pockets[1].centre.tolist() == [1.0, 2.0, 3.0]
        assert pockets[1].size.tolist() == [10.0, 11.0, 12.0]


class TestLigandPreparation:
    def test_conformers_are_centred_and_typed(self):
        ligand = prepare_ligand("CC(=O)Nc1ccc(O)cc1", n_conformers=3)
        assert ligand.conformers.shape[1] == len(ligand.atoms) == 11
        assert np.allclose(ligand.conformers.mean(axis=1), 0.0, atol=1e-8)
        # Paracetamol: the phenol OH and the amide NH donate; the two oxygens
        # accept. The amide nitrogen does NOT accept -- its lone pair is
        # conjugated into the carbonyl -- and awarding it an acceptor would
        # hand out the heaviest term in the scoring function for free.
        assert ligand.atoms.donor.sum() == 2
        assert ligand.atoms.acceptor.sum() == 2
        assert ligand.atoms.radius[ligand.atoms.hydrophobic].min() == xs_radius("C")

    def test_aromatic_carbons_are_hydrophobic_but_amide_carbon_is_not(self):
        ligand = prepare_ligand("CC(=O)Nc1ccc(O)cc1", n_conformers=1)
        # 8 carbons total; the carbonyl carbon and the phenol-bearing ring carbon
        # both touch a heteroatom, as does the ring carbon bonded to N.
        assert int(ligand.atoms.hydrophobic.sum()) == 5

    @pytest.mark.parametrize(
        ("smiles", "fragment"),
        [
            ("not a molecule", "unparsable"),
            ("CCO", "too small"),
            ("[Se]c1ccccc1C(=O)NCCCCN", "unscorable"),
        ],
    )
    def test_rejects_undockable_molecules(self, smiles, fragment):
        with pytest.raises(LigandError, match=fragment):
            prepare_ligand(smiles, n_conformers=1)

    def test_weight_limit_is_enforced(self):
        peptide = "N" + "CC(=O)N" * 14 + "CC(=O)O"
        with pytest.raises(LigandError):
            prepare_ligand(peptide, n_conformers=1, limits=LigandFilter(max_molecular_weight=300))


class TestRanking:
    @staticmethod
    def _molecules(n: int) -> list[Molecule]:
        return [Molecule(smiles=f"C{'C' * i}O", spectrum_ids=(f"{i:04d}",)) for i in range(n)]

    @staticmethod
    def _results(molecules, affinities, target_ids=(1, 2, 3, 4, 5)):
        from biohack.bind.engine import DockingResult

        return {
            molecule.smiles: [
                DockingResult(
                    target_id=target_id,
                    affinity=float(affinities[row, column]),
                    raw_energy=float(affinities[row, column]),
                    conformer_index=0,
                    coords=np.zeros((3, 3)),
                )
                for column, target_id in enumerate(target_ids)
            ]
            for row, molecule in enumerate(molecules)
        }

    def test_one_molecule_cannot_win_every_target(self):
        """The sanity check from the brief, enforced by the assignment step."""
        molecules = self._molecules(6)
        affinities = np.full((6, 5), -4.0)
        affinities[0, :] = -12.0  # a promiscuous blob that out-scores everything
        for row in range(1, 6):
            affinities[row, row - 1] = -9.0

        affinity, selectivity, combined, docked = score_matrix(
            molecules, self._results(molecules, affinities), [1, 2, 3, 4, 5]
        )
        guesses = choose_guesses(docked, affinity, selectivity, combined, [1, 2, 3, 4, 5])
        rank_one = [g.smiles for g in guesses if g.rank == 1]
        assert len(rank_one) == 5
        assert len(set(rank_one)) == 5
        assert sanity_check(guesses, [1, 2, 3, 4, 5]) == []

    def test_three_guesses_per_target_and_no_more(self):
        molecules = self._molecules(8)
        rng = np.random.default_rng(5)
        affinities = rng.uniform(-11.0, -3.0, size=(8, 5))
        affinity, selectivity, combined, docked = score_matrix(
            molecules, self._results(molecules, affinities), [1, 2, 3, 4, 5]
        )
        guesses = choose_guesses(docked, affinity, selectivity, combined, [1, 2, 3, 4, 5])
        for target_id in [1, 2, 3, 4, 5]:
            rows = [g for g in guesses if g.target_id == target_id]
            assert len(rows) == MAX_GUESSES_PER_TARGET
            assert sorted(g.rank for g in rows) == [1, 2, 3]
            assert len({g.spectrum_id for g in rows}) == MAX_GUESSES_PER_TARGET

    def test_extra_spectra_for_one_molecule_take_the_free_slots(self):
        """If two pictures gave the same structure, both are worth guessing."""
        molecules = [
            Molecule(smiles="CCO", spectrum_ids=("0001", "0002")),
            Molecule(smiles="CCCO", spectrum_ids=("0003",)),
        ]
        affinities = np.array([[-10.0], [-5.0]])
        affinity, selectivity, combined, docked = score_matrix(
            molecules, self._results(molecules, affinities, target_ids=(1,)), [1]
        )
        guesses = choose_guesses(docked, affinity, selectivity, combined, [1])
        assert [(g.spectrum_id, g.rank) for g in guesses] == [
            ("0001", 1),
            ("0002", 2),
            ("0003", 3),
        ]

    def test_write_targets_csv_rejects_a_fourth_guess(self, tmp_path):
        from biohack.bind.report import Guess

        guesses = [
            Guess(1, f"{i:04d}", i, "CCO", -5.0, 0.0, -5.0) for i in range(1, 5)
        ]
        with pytest.raises(ValueError, match="score zero"):
            write_targets_csv(tmp_path / "targets.csv", guesses)

    def test_write_targets_csv_format(self, tmp_path):
        from biohack.bind.report import Guess

        path = tmp_path / "targets.csv"
        write_targets_csv(
            path,
            [
                Guess(2, "0009", 1, "CCO", -8.0, -1.0, -9.0),
                Guess(1, "0007a", 1, "CCC", -7.0, -0.5, -7.5),
            ],
        )
        with path.open(newline="") as handle:
            rows = list(csv.reader(handle))
        assert rows == [
            ["target_id", "spectrum_id", "rank"],
            ["1", "0007a", "1"],
            ["2", "0009", "1"],
        ]


class TestStructuresInput:
    def test_spectra_sharing_a_structure_are_grouped(self, tmp_path):
        path = tmp_path / "structures.csv"
        path.write_text(
            "spectrum_id,smiles,inchikey14\n"
            "0002,CCO,\n"
            "0001,CCO,\n"
            "0003,CCC,\n"
            "0004,,\n"  # no call: nothing to dock
        )
        molecules = read_structures(path)
        assert [(m.smiles, m.spectrum_ids) for m in molecules] == [
            ("CCC", ("0003",)),
            ("CCO", ("0001", "0002")),
        ]

    def test_empty_structures_file_is_not_an_error(self, tmp_path):
        path = tmp_path / "structures.csv"
        path.write_text("spectrum_id,smiles,inchikey14\n")
        assert read_structures(path) == []


class TestTorsions:
    """The torsion tree is pure geometry, so it can be checked exactly."""

    @staticmethod
    def _ligand(smiles: str):
        # The size filter is about keeping a docking run finite; it has nothing
        # to say about whether the torsion geometry is right.
        return prepare_ligand(
            smiles, n_conformers=1, limits=LigandFilter(min_heavy_atoms=1)
        )

    @pytest.mark.parametrize(
        ("smiles", "expected"),
        [
            ("c1ccccc1C(=O)O", 1),  # only the ring-to-carboxyl bond turns
            ("CC(=O)Nc1ccccc1", 1),  # the amide is planar and does not
            ("C1CCCCC1", 0),  # a ring has no acyclic single bonds
            ("CCOCC", 2),  # terminal methyls move no heavy atoms
            ("CC(C)Cc1ccc(C(C)C(=O)O)cc1", 4),  # ibuprofen
        ],
    )
    def test_torsion_counts(self, smiles, expected):
        assert self._ligand(smiles).torsions.n_torsions == expected

    def test_rotation_is_rigid(self):
        """Turning a bond must not stretch the molecule, only reshape it."""
        ligand = self._ligand("CCCCCC(=O)NCCc1ccc(OC)cc1")
        tree = ligand.torsions
        start = ligand.conformers[0]
        rng = np.random.default_rng(1)
        turned = tree.apply(start, rng.uniform(-np.pi, np.pi, tree.n_torsions))

        bonded = [
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
            for bond in ligand.mol.GetBonds()
            if bond.GetBeginAtom().GetAtomicNum() > 1 and bond.GetEndAtom().GetAtomicNum() > 1
        ]
        for i, j in bonded:
            before = np.linalg.norm(start[i] - start[j])
            after = np.linalg.norm(turned[i] - turned[j])
            assert after == pytest.approx(before, abs=1e-8)

    def test_zero_angles_change_nothing(self):
        ligand = self._ligand("CCCCCC(=O)NCCc1ccc(OC)cc1")
        tree = ligand.torsions
        unchanged = tree.apply(ligand.conformers[0], np.zeros(tree.n_torsions))
        assert np.allclose(unchanged, ligand.conformers[0])

    def test_a_torsion_actually_moves_something(self):
        ligand = self._ligand("CCCCCC(=O)NCCc1ccc(OC)cc1")
        tree = ligand.torsions
        for index in range(tree.n_torsions):
            angles = np.zeros(tree.n_torsions)
            angles[index] = np.pi / 2
            moved = tree.apply(ligand.conformers[0], angles)
            displacement = np.linalg.norm(moved - ligand.conformers[0], axis=1)
            assert (displacement > 1e-6).sum() >= 1
            # The atom on the axis itself never moves.
            assert displacement[tree.axis_origin[index]] == pytest.approx(0.0, abs=1e-9)

    def test_internal_pairs_skip_near_neighbours(self):
        """Pairs held rigid by the bonds between them are not scored."""
        from rdkit import Chem

        ligand = self._ligand("CCCCCC(=O)NCCc1ccc(OC)cc1")
        tree = ligand.torsions
        heavy = [a.GetIdx() for a in ligand.mol.GetAtoms() if a.GetAtomicNum() > 1]
        topological = Chem.GetDistanceMatrix(ligand.mol)
        for i, j in zip(tree.pair_i, tree.pair_j, strict=True):
            assert topological[heavy[i], heavy[j]] >= 4

    def test_a_rigid_molecule_has_no_internal_pairs(self):
        tree = self._ligand("c1ccc2ccccc2c1").torsions
        assert tree.n_torsions == 0
        assert len(tree.pair_i) == 0


class TestSearch:
    """End-to-end behaviour of the two-stage search, on a synthetic receptor."""

    @staticmethod
    def _setup():
        """A ring of hydrophobic atoms: a crude pocket with a clear minimum."""
        angles = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        shell = np.stack(
            [7.0 * np.cos(angles), 7.0 * np.sin(angles), np.zeros_like(angles)], axis=1
        )
        shell = np.vstack([shell, shell + [0, 0, 3.0], shell - [0, 0, 3.0]])
        receptor = _atoms(
            shell,
            radius=np.full(len(shell), 1.9),
            hydrophobic=np.ones(len(shell), bool),
            donor=np.zeros(len(shell), bool),
            acceptor=np.zeros(len(shell), bool),
        )
        pocket = Pocket(1, np.zeros(3), np.full(3, 12.0))
        grids = build_grid_maps(receptor, pocket, set(canonical_type_keys()), spacing=0.4)
        ligand = prepare_ligand(
            "CC(C)Cc1ccccc1", n_conformers=4, limits=LigandFilter(min_heavy_atoms=1)
        )
        return grids, ligand, pocket

    def test_search_finds_a_bound_pose_inside_the_box(self):
        from biohack.bind.search import SearchSettings, dock_conformers

        grids, ligand, pocket = self._setup()
        pose = dock_conformers(
            ligand.conformers, ligand.atoms, grids, tree=ligand.torsions,
            settings=SearchSettings(n_steps=8, n_refine=2, n_refine_steps=2),
        )
        assert pose.raw_energy < -1.0, "the search did not find any favourable contact"
        assert pocket.contains(pose.coords).all(), "the pose left the box it was confined to"
        assert pose.coords.shape == (len(ligand.atoms), 3)

    def test_search_is_reproducible(self):
        """Same seed, same answer: the submission has to be rerunnable."""
        from biohack.bind.search import SearchSettings, dock_conformers

        grids, ligand, _ = self._setup()
        settings = SearchSettings(n_steps=6, n_refine=1, n_refine_steps=1)
        first = dock_conformers(
            ligand.conformers, ligand.atoms, grids, tree=ligand.torsions, settings=settings
        )
        second = dock_conformers(
            ligand.conformers, ligand.atoms, grids, tree=ligand.torsions, settings=settings
        )
        assert first.raw_energy == pytest.approx(second.raw_energy)
        assert np.allclose(first.coords, second.coords)

    def test_refinement_never_makes_the_pose_worse(self):
        """Stage 2 is only allowed to improve on stage 1, never to undo it."""
        from biohack.bind.search import SearchSettings, dock_conformers

        grids, ligand, _ = self._setup()
        rigid = dock_conformers(
            ligand.conformers, ligand.atoms, grids, tree=ligand.torsions,
            settings=SearchSettings(n_steps=8, n_refine=0),
        )
        refined = dock_conformers(
            ligand.conformers, ligand.atoms, grids, tree=ligand.torsions,
            settings=SearchSettings(n_steps=8, n_refine=3, n_refine_steps=3),
        )
        assert refined.total_energy <= rigid.total_energy + 1e-9

    def test_reported_energy_is_the_unsoftened_one(self):
        """Placement softens the steric wall; the answer must not be softened.

        Regression test. Rescoring the returned pose through the grid at full
        repulsion has to reproduce the energy the pose claims, or we are
        reporting a number from the placement stage's easier scoring function.
        """
        from biohack.bind.search import SearchSettings, dock_conformers

        grids, ligand, _ = self._setup()
        pose = dock_conformers(
            ligand.conformers, ligand.atoms, grids, tree=ligand.torsions,
            settings=SearchSettings(n_steps=8, n_refine=2, n_refine_steps=2),
        )
        rescored = float(
            grids.score(pose.coords, grids.indices_for(ligand.atoms), 1.0)
        )
        assert rescored == pytest.approx(pose.raw_energy, abs=1e-6)

    def test_a_rigid_molecule_is_polished_too(self):
        """A molecule with no rotatable bonds still needs the full-repulsion pass.

        Regression test: refinement used to be skipped when there was nothing
        to turn, which left the pose wherever the softened placement put it,
        overlap and all.
        """
        from biohack.bind.search import SearchSettings, dock_conformers

        grids, _, _ = self._setup()
        rigid_ligand = prepare_ligand(
            "c1ccc2ccccc2c1", n_conformers=2, limits=LigandFilter(min_heavy_atoms=1)
        )
        assert rigid_ligand.torsions.n_torsions == 0

        unpolished = dock_conformers(
            rigid_ligand.conformers, rigid_ligand.atoms, grids,
            tree=rigid_ligand.torsions, settings=SearchSettings(n_steps=8, n_refine=0),
        )
        polished = dock_conformers(
            rigid_ligand.conformers, rigid_ligand.atoms, grids,
            tree=rigid_ligand.torsions,
            settings=SearchSettings(n_steps=8, n_refine=3, n_refine_steps=3),
        )
        assert polished.total_energy <= unpolished.total_energy + 1e-9

    def test_internal_energy_ignores_where_the_molecule_is(self):
        """Ligand strain is a property of its shape, not its place in the box."""
        from scipy.spatial.transform import Rotation

        from biohack.bind.search import _Objective

        grids, ligand, _ = self._setup()
        objective = _Objective(
            grids, ligand.conformers[0], grids.indices_for(ligand.atoms),
            ligand.torsions, flexible=True,
        )
        here = objective.internal_energy(ligand.conformers[0])
        moved = Rotation.from_rotvec([0.3, -1.1, 0.7]).apply(ligand.conformers[0]) + [4, -2, 1]
        assert objective.internal_energy(moved) == pytest.approx(here)


class TestRegressions:
    """One test per bug found in review, so none of them can come back."""

    def test_grid_reaches_its_last_node_without_a_phantom_penalty(self):
        """The outermost cell of the box is inside the box.

        Clamping the position with the *index* limit left the top cell
        unreachable and charged an out-of-box penalty for being in the box --
        up to 1.6 kcal/mol per atom per axis, carried into every affinity.
        """
        from biohack.bind.scoring import GridMaps

        n = 6
        maps = np.zeros((1, n, n, n), dtype=np.float32)
        for i in range(n):
            maps[0, i, :, :] = i  # an exactly linear field: f(i) = i
        spacing = 0.4
        grids = GridMaps(
            origin=np.zeros(3),
            spacing=spacing,
            attractive=maps,
            repulsive=np.zeros_like(maps),
            type_index={(1.9, True, False, False): 0},
            pocket=Pocket(1, np.full(3, (n - 1) * spacing / 2), np.full(3, (n - 1) * spacing)),
        )
        index = np.array([0], dtype=np.intp)
        for fractional in (0.0, 2.5, 3.9, 4.5, 5.0):
            point = np.array([[fractional * spacing, 0.8, 0.8]])
            assert float(grids.score(point, index)) == pytest.approx(fractional, abs=1e-5)

        # Genuinely outside, though, still costs.
        beyond = np.array([[6.0 * spacing, 0.8, 0.8]])
        assert float(grids.score(beyond, index)) > 5.0

    @pytest.mark.parametrize(
        ("smiles", "accepts", "why"),
        [
            ("CC(=O)Nc1ccc(O)cc1", False, "amide lone pair is conjugated"),
            ("c1ccncc1C(=O)O", True, "pyridine lone pair is free"),
            ("c1cc[nH]c1C(=O)O", False, "pyrrole lone pair is in the ring"),
            ("CCCC[NH3+]", False, "ammonium has no lone pair"),
            ("CCN(CC)CCCC", True, "tertiary amine accepts"),
        ],
    )
    def test_nitrogen_accepts_only_when_it_has_a_lone_pair(self, smiles, accepts, why):
        """Not every nitrogen is an acceptor.

        Marking them all acceptors hands out the heaviest-weighted term in the
        scoring function for free, and biases ranking towards amine- and
        amide-rich molecules.
        """
        ligand = prepare_ligand(smiles, n_conformers=1, limits=LigandFilter(min_heavy_atoms=1))
        nitrogens = [
            index
            for index, atom in enumerate(ligand.mol.GetAtoms())
            if atom.GetSymbol() == "N" and index < len(ligand.atoms)
        ]
        assert any(bool(ligand.atoms.acceptor[i]) == accepts for i in nitrogens), why

    def test_disconnected_fragments_keep_their_torsions(self):
        """Rooting the torsion walk once froze every other component."""
        from biohack.bind.torsions import is_rotatable

        for smiles in ("CCCCCCC.CCCCC", "OC(=O)CCCCC.CCCCCCCC"):
            ligand = prepare_ligand(
                smiles, n_conformers=1, limits=LigandFilter(min_heavy_atoms=1)
            )
            rotatable = sum(1 for bond in ligand.mol.GetBonds() if is_rotatable(bond))
            assert ligand.torsions.n_torsions == rotatable

    def test_an_undocked_target_cannot_win_or_skew_the_mean(self):
        """A molecule too big for a box is unmeasured there, not scored zero.

        Scoring it 0.0 dragged its mean up and handed it a large artificial
        selectivity bonus on the targets it did fit, which is the opposite of
        what the selectivity term is for.
        """
        from biohack.bind.engine import DockingResult

        nan = float("nan")
        # "0002" is too big for targets 2 and 3, and a weaker binder than
        # "0001" at target 1. Two more molecules so the one-to-one assignment
        # has somewhere else to go and the test is not decided by arithmetic.
        molecules = [
            Molecule("CCO", ("0001",)),
            Molecule("CCCO", ("0002",)),
            Molecule("CCCCO", ("0003",)),
            Molecule("CCCCCO", ("0004",)),
        ]
        affinities = np.array(
            [
                [-11.0, -9.0, -9.0],
                [-9.5, nan, nan],
                [-8.0, -10.5, -8.0],
                [-8.0, -8.0, -10.5],
            ]
        )
        results = {
            molecule.smiles: [
                DockingResult(target_id, float(affinities[row, column]), 0.0, 0, np.zeros((3, 3)))
                for column, target_id in enumerate([1, 2, 3])
            ]
            for row, molecule in enumerate(molecules)
        }
        affinity, selectivity, combined, docked = score_matrix(molecules, results, [1, 2, 3])

        # The weaker binder must not beat the stronger one at target 1. Scoring
        # the undocked cells 0.0 used to make exactly this comparison come out
        # backwards.
        assert combined[0, 0] < combined[1, 0]
        # Unmeasured cells are not scores.
        assert np.isinf(combined[1, 1]) and np.isinf(combined[1, 2])

        guesses = choose_guesses(docked, affinity, selectivity, combined, [1, 2, 3])
        rank_one = {g.target_id: g.spectrum_id for g in guesses if g.rank == 1}
        assert rank_one[1] == "0001"
        # And it is never the top answer for a box it was never docked into.
        assert "0002" not in {rank_one[2], rank_one[3]}

    def test_an_elongated_molecule_is_not_rejected_by_the_short_box_edge(self):
        """The fit check compared a ligand against the box's shortest edge."""
        from biohack.bind.engine import _fits_in_box

        ligand = prepare_ligand(
            "C" * 24,
            n_conformers=4,
            limits=LigandFilter(min_heavy_atoms=1, max_rotatable_bonds=40),
        )
        long_thin_box = Pocket(1, np.zeros(3), np.array([30.0, 12.0, 12.0]))
        assert _fits_in_box(ligand, long_thin_box)
        tiny_box = Pocket(1, np.zeros(3), np.array([6.0, 6.0, 6.0]))
        assert not _fits_in_box(ligand, tiny_box)

    def test_two_spellings_of_one_structure_are_one_molecule(self, tmp_path):
        """Grouping on raw text let one structure take two guess slots."""
        path = tmp_path / "structures.csv"
        path.write_text(
            "spectrum_id,smiles,inchikey14\n0001,Oc1ccccc1,\n0002,c1ccccc1O,\n0003,OCC,\n"
        )
        molecules = read_structures(path)
        assert len(molecules) == 2
        phenol = next(m for m in molecules if m.smiles != "CCO")
        assert phenol.spectrum_ids == ("0001", "0002")

    def test_a_corrupt_cache_is_rebuilt_rather_than_fatal(self, tmp_path):
        """A truncated npz raises BadZipFile, which is not an OSError."""
        from biohack.bind.engine import _read_cache, _read_grid_cache

        broken = tmp_path / "broken.npz"
        broken.write_bytes(b"PK\x03\x04 definitely not a zip")
        assert _read_cache(broken, [1, 2, 3]) is None
        assert _read_grid_cache(broken, Pocket(1, np.zeros(3), np.full(3, 10.0))) is None

    def test_cache_fingerprint_tracks_the_receptor_inputs(self, tmp_path):
        """A corrected pockets.csv must not return the old answers."""
        from biohack.bind.engine import DockingConfig

        proteins = tmp_path / "proteins"
        proteins.mkdir()
        pockets = proteins / "pockets.csv"
        pockets.write_text(
            "target_id,centre_x,centre_y,centre_z,size_x,size_y,size_z\n1,1,2,3,10,10,10\n"
        )
        before = DockingConfig(proteins_dir=proteins).fingerprint()
        pockets.write_text(
            "target_id,centre_x,centre_y,centre_z,size_x,size_y,size_z\n1,9,2,3,10,10,10\n"
        )
        assert DockingConfig(proteins_dir=proteins).fingerprint() != before

    def test_shared_flags_must_follow_the_subcommand(self):
        """They used to be accepted before it, and silently ignored."""
        from biohack.bind.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(["run", "--spacing", "0.8", "--conformers", "4"])
        assert (args.spacing, args.conformers) == (0.8, 4)
        with pytest.raises(SystemExit):
            parser.parse_args(["--spacing", "0.8", "run"])

    @pytest.mark.parametrize(
        ("name", "residue", "expected"),
        [
            (" CA ", "ALA", "C"),  # alpha carbon
            ("CA  ", "CA", "CA"),  # calcium ion
            ("CL  ", "CL", "CL"),  # chloride, not carbon
            ("NA  ", "NA", "NA"),  # sodium, not nitrogen
            (" OG1", "THR", "O"),
        ],
    )
    def test_element_is_inferred_without_the_element_column(self, name, residue, expected):
        """Falling back to the first letter made chloride a hydrophobic carbon
        and sodium a hydrogen-bond donor."""
        from biohack.bind.receptor import _element_of

        line = (
            "HETATM" + f"{1:5d}" + " " + name + " " + residue.ljust(3) + " A" + f"{1:4d}"
            + "    " + f"{1.0:8.3f}{2.0:8.3f}{3.0:8.3f}" + "  1.00  0.00"
        )
        assert _element_of(line, name.strip()) == expected

    def test_a_spectrum_is_never_guessed_twice_for_one_target(self):
        """Two structures can name the same spectrum; it is still one guess."""
        from biohack.bind.engine import DockingResult

        molecules = [Molecule("CCO", ("0001",)), Molecule("CCCO", ("0001", "0002"))]
        affinities = np.array([[-9.0], [-10.0]])
        results = {
            molecule.smiles: [
                DockingResult(1, float(affinities[row, 0]), 0.0, 0, np.zeros((3, 3)))
            ]
            for row, molecule in enumerate(molecules)
        }
        affinity, selectivity, combined, docked = score_matrix(molecules, results, [1])
        guesses = choose_guesses(docked, affinity, selectivity, combined, [1])
        ids = [g.spectrum_id for g in guesses]
        assert len(ids) == len(set(ids))


class TestAtomTypeCoverage:
    """Every atom type the ligand rules can emit needs a grid map.

    `TestGridMaps` checks the maps are right for every type in the list.
    This checks the list itself: a typing rule that emits a key nobody
    listed is not a bad score but a `KeyError`, and the caller files the
    molecule under "skipped" next to the legitimate rejections, where it
    does not read as a failure. That is how two thirds of a run went
    missing once already.
    """

    # Between them these exercise every element in DOCKABLE_ELEMENTS, both
    # settings of each flag, and every branch of `_nitrogen_accepts`.
    MOLECULES = (
        "CCCC",  # carbon with no polar neighbour
        "CCO",  # carbon bonded to oxygen, and a hydroxyl
        "CC(N)=O",  # amide: N-H donates, lone pair conjugated away
        "CN(C)C(C)=O",  # tertiary amide: neither donor nor acceptor
        "CS(=O)(=O)NC",  # sulfonamide nitrogen, and sulfur
        "C[NH3+]",  # protonated amine: donates, lone pair spoken for
        "c1ccncc1",  # pyridine: accepts, carries no hydrogen
        "c1cc[nH]c1",  # pyrrole N-H: donates, lone pair in the ring
        "Cn1cccc1",  # N-substituted pyrrole: neither
        "NC(N)=N",  # guanidine
        "COP(=O)(O)O",  # phosphorus
        "Fc1ccccc1",
        "Clc1ccccc1",
        "Brc1ccccc1",
        "Ic1ccccc1",
    )

    def test_the_sample_covers_every_dockable_element(self):
        """Guards the list above: a newly dockable element needs a molecule here."""
        from rdkit import Chem

        seen: set[str] = set()
        for smiles in self.MOLECULES:
            mol = Chem.MolFromSmiles(smiles)
            assert mol is not None, f"unparsable test molecule: {smiles}"
            seen |= {
                atom.GetSymbol().upper()
                for atom in mol.GetAtoms()
                if atom.GetAtomicNum() > 1
            }
        assert DOCKABLE_ELEMENTS <= seen

    def test_every_typed_atom_has_a_grid_map(self):
        canonical = set(canonical_type_keys())
        for smiles in self.MOLECULES:
            ligand = prepare_ligand(
                smiles, n_conformers=1, limits=LigandFilter(min_heavy_atoms=1)
            )
            missing = set(ligand.atoms.type_keys()) - canonical
            assert not missing, f"{smiles} types atoms with no map: {sorted(missing)}"

    def test_nitrogen_with_no_free_lone_pair_is_covered(self):
        """The two keys whose absence stopped the run."""
        canonical = set(canonical_type_keys())
        assert (XS_RADII["N"], False, True, False) in canonical, "amide N-H"
        assert (XS_RADII["N"], False, False, False) in canonical, "tertiary amide N"


class TestGridCache:
    def test_a_cache_missing_an_atom_type_is_rejected(self, tmp_path):
        """Geometry alone is not enough to trust a cached set of maps.

        A cache written before a type was added to the list loads cleanly and
        then raises inside a worker, one molecule at a time, so the run looks
        healthy until its results are read. Everyone who docked before the
        list was corrected has such a cache on disk.
        """
        from biohack.bind.engine import _read_grid_cache

        receptor = _atoms(
            [[0.0, 0.0, 0.0]],
            radius=[1.9],
            hydrophobic=[True],
            donor=[False],
            acceptor=[False],
        )
        pocket = Pocket(1, np.zeros(3), np.full(3, 4.0))
        complete = set(canonical_type_keys())
        short = set(sorted(complete)[:-1])

        for keys, readable in ((complete, True), (short, False)):
            grids = build_grid_maps(receptor, pocket, keys, spacing=0.5)
            path = tmp_path / f"{len(keys)}-keys.npz"
            np.savez_compressed(
                path,
                origin=grids.origin,
                spacing=grids.spacing,
                attractive=grids.attractive,
                repulsive=grids.repulsive,
                keys=np.array(sorted(keys), dtype=float),
            )
            assert (_read_grid_cache(path, pocket) is not None) is readable
