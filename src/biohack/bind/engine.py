"""Running the docking: configuration, grid caching and one molecule at a time.

Two caches live under `cache/bind/`, both keyed by a hash of the settings that
produced them, so changing the grid spacing or the search effort invalidates
them rather than silently mixing results:

* **grids** — the receptor energy field per target. Minutes to build, reused by
  every molecule and every rerun.
* **scores** — one file per molecule, holding its best pose in each of the five
  boxes. This is what makes an interrupted run cheap to resume.

Nothing here touches the network.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from biohack.bind.chem import canonical_type_keys
from biohack.bind.ligand import Ligand, LigandError, LigandFilter, prepare_ligand
from biohack.bind.pockets import Pocket, read_pockets
from biohack.bind.receptor import Receptor, load_receptor
from biohack.bind.scoring import GridMaps, affinity, build_grid_maps
from biohack.bind.search import Pose, SearchSettings, dock_conformers

TARGET_IDS = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class DockingConfig:
    """Everything that decides what a docking run produces."""

    proteins_dir: Path = Path("data/proteins")
    cache_dir: Path = Path("cache/bind")
    grid_spacing: float = 0.4
    n_conformers: int = 16
    keep_waters: bool = False
    search: SearchSettings = field(default_factory=SearchSettings)
    limits: LigandFilter = field(default_factory=LigandFilter)

    def fingerprint(self) -> str:
        """Short hash of everything that decides the answers.

        This namespaces both caches, so anything left out of it is something a
        stale cache can silently survive. That includes the *inputs*: if a
        corrected `pockets.csv` or a replaced PDB did not change the hash, a
        re-run would hand back the old answers computed against the old
        geometry, with no error anywhere.
        """
        payload = {
            # Bumped whenever the meaning of a cached file changes, or when a
            # code change alters results without changing any setting -- the
            # scoring weights and the search algorithm are not hashable here.
            "cache_format": 3,
            "grid_spacing": self.grid_spacing,
            "n_conformers": self.n_conformers,
            "keep_waters": self.keep_waters,
            "search": asdict(self.search),
            "limits": asdict(self.limits),
            "receptors": self._receptor_digest(),
        }
        blob = json.dumps(payload, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:12]

    def _receptor_digest(self) -> str:
        """Hash of the pocket definitions and the target structures."""
        digest = hashlib.sha256()
        digest.update(str(self.proteins_dir).encode())
        for path in sorted(self.proteins_dir.glob("*")):
            if path.suffix.lower() not in (".pdb", ".csv"):
                continue
            digest.update(path.name.encode())
            try:
                digest.update(path.read_bytes())
            except OSError:
                digest.update(b"<unreadable>")
        return digest.hexdigest()[:16]


@dataclass(frozen=True)
class DockingResult:
    """What one molecule scored in one box."""

    target_id: int
    affinity: float
    """kcal/mol after the rotatable-bond correction; lower binds better."""
    raw_energy: float
    conformer_index: int
    coords: np.ndarray


def _ligand_cache_path(config: DockingConfig, smiles: str) -> Path:
    digest = hashlib.sha256(smiles.encode()).hexdigest()[:16]
    # Two levels of fan-out so no single directory holds thousands of files.
    return config.cache_dir / "scores" / config.fingerprint() / digest[:2] / f"{digest}.npz"


def _grid_cache_path(config: DockingConfig, target_id: int) -> Path:
    return config.cache_dir / "grids" / config.fingerprint() / f"target_{target_id}.npz"


def load_targets(config: DockingConfig) -> tuple[dict[int, Receptor], dict[int, Pocket]]:
    """Parse the five PDB files and their docking boxes.

    Only `prepare` needs the receptors themselves; everywhere else wants the
    pockets alone and should call `read_pockets` rather than parse five PDBs to
    throw them away.
    """
    pockets = read_pockets(config.proteins_dir / "pockets.csv")
    receptors = {
        target_id: load_receptor(
            config.proteins_dir / f"target_{target_id}.pdb", keep_waters=config.keep_waters
        )
        for target_id in sorted(pockets)
    }
    return receptors, pockets


def get_grids(config: DockingConfig, target_id: int, rebuild: bool = False) -> GridMaps:
    """Load a target's grid maps from cache, building them if needed."""
    path = _grid_cache_path(config, target_id)
    pockets = read_pockets(config.proteins_dir / "pockets.csv")
    pocket = pockets[target_id]

    if path.exists() and not rebuild:
        grids = _read_grid_cache(path, pocket)
        if grids is not None:
            return grids
        # Unreadable or inconsistent: fall through and rebuild rather than
        # making a human delete the file before anything will run again.

    receptor = load_receptor(
        config.proteins_dir / f"target_{target_id}.pdb", keep_waters=config.keep_waters
    )
    keys = canonical_type_keys()
    grids = build_grid_maps(
        receptor.atoms, pocket, set(keys), spacing=config.grid_spacing
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(grids.type_index, key=lambda key: grids.type_index[key])
    # Write then rename, so interrupting a build that takes a minute cannot
    # leave a truncated file for the next run to trip over.
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        origin=grids.origin,
        spacing=grids.spacing,
        attractive=grids.attractive,
        repulsive=grids.repulsive,
        keys=np.array(ordered, dtype=float),
    )
    temporary.replace(path)
    return grids


def _read_grid_cache(path: Path, pocket: Pocket) -> GridMaps | None:
    """Load cached grid maps, or None if they cannot be trusted.

    A truncated npz raises `zipfile.BadZipFile`, which is not an `OSError`, so
    the exception handling here is deliberately broad: any failure to read a
    cache is a reason to rebuild it, never a reason to stop the run.
    """
    try:
        with np.load(path) as stored:
            grids = GridMaps(
                origin=stored["origin"],
                spacing=float(stored["spacing"]),
                attractive=stored["attractive"],
                repulsive=stored["repulsive"],
                type_index={tuple(key): index for index, key in enumerate(_decode_keys(stored))},
                pocket=pocket,
            )
    except Exception:
        return None

    # Belt and braces against a cache keyed on the wrong geometry: the maps
    # must actually cover the box they are about to be used with.
    counts = np.array(grids.shape, dtype=float)
    expected_origin = pocket.centre - (counts - 1) * grids.spacing / 2.0
    if not np.allclose(grids.origin, expected_origin, atol=1e-6):
        return None

    # A cache written before a typing rule changed covers too few atom types,
    # and the shortfall does not show up here: it surfaces later as a KeyError
    # inside a worker, one molecule at a time, long after the run looks
    # healthy. Too few types is as good a reason to rebuild as an unreadable
    # file, and cheaper than asking everyone to clear their cache by hand.
    if not set(canonical_type_keys()).issubset(grids.type_index):
        return None
    return grids


def _decode_keys(stored: np.lib.npyio.NpzFile) -> list[tuple[float, bool, bool, bool]]:
    return [
        (float(row[0]), bool(row[1]), bool(row[2]), bool(row[3])) for row in stored["keys"]
    ]


def dock_molecule(
    smiles: str,
    config: DockingConfig,
    grids: dict[int, GridMaps],
    use_cache: bool = True,
) -> list[DockingResult]:
    """Dock one molecule into every prepared box.

    Args:
        smiles: the molecule to dock.
        config: run settings, also deciding where the cache lives.
        grids: prepared grid maps, keyed by target id.
        use_cache: read and write the per-molecule cache.

    Returns:
        One `DockingResult` per target, in target order.

    Raises:
        LigandError: the molecule could not be prepared (too big, unparsable,
            would not embed). Callers are expected to record and skip these.
    """
    cache_path = _ligand_cache_path(config, smiles)
    if use_cache and cache_path.exists():
        cached = _read_cache(cache_path, sorted(grids))
        if cached is not None:
            return cached

    ligand = prepare_ligand(
        smiles, n_conformers=config.n_conformers, limits=config.limits
    )

    results: list[DockingResult] = []
    for target_id in sorted(grids):
        grid = grids[target_id]
        if not _fits_in_box(ligand, grid.pocket):
            # A molecule that cannot physically sit in the box was never docked
            # here. That is "no measurement", not "scored zero": a 0.0 sits far
            # above the real -5 to -12 range, and feeding it to the ranking
            # would drag the molecule's mean up and hand it a large bogus
            # selectivity bonus on the targets it *did* fit. NaN says so.
            results.append(
                DockingResult(
                    target_id=target_id,
                    affinity=float("nan"),
                    raw_energy=float("nan"),
                    conformer_index=0,
                    coords=np.full((len(ligand.atoms), 3), np.nan),
                )
            )
            continue
        pose: Pose = dock_conformers(
            ligand.conformers,
            ligand.atoms,
            grid,
            tree=ligand.torsions,
            settings=config.search,
        )
        results.append(
            DockingResult(
                target_id=target_id,
                affinity=affinity(pose.raw_energy, ligand.n_rotatable_bonds),
                raw_energy=pose.raw_energy,
                conformer_index=pose.conformer_index,
                coords=pose.coords,
            )
        )

    if use_cache:
        _write_cache(cache_path, results)
    return results


def _fits_in_box(ligand: Ligand, pocket: Pocket) -> bool:
    """Could this molecule fit inside the box in some orientation?

    Comparing the ligand's bounding sphere to the sphere inscribed in the box
    is far too strict: it judges an elongated molecule against the box's
    *shortest* edge, so something that would lie comfortably along a 24.6 A
    axis is rejected for not fitting a 20.8 A one. On the real candidate set
    that rejected 16 of the 40 largest molecules.

    Instead we measure the ligand's extent along its own principal axes and
    check, longest against longest, that it could be laid into the box. This is
    still approximate -- a rotated molecule is not a box -- but it errs the
    right way, and the search applies a real out-of-box penalty regardless, so
    this is only an optimisation to avoid hopeless searches.
    """
    extents = []
    for conformer in ligand.conformers:
        centred = conformer - conformer.mean(axis=0)
        # Principal axes: the directions the molecule actually extends along.
        _, _, axes = np.linalg.svd(centred, full_matrices=False)
        projected = centred @ axes.T
        extents.append(projected.max(axis=0) - projected.min(axis=0))
    # The most compact conformer is the one that has to fit.
    smallest = min(extents, key=lambda e: float(np.sort(e)[::-1][0]))
    return bool(np.all(np.sort(smallest)[::-1] <= np.sort(pocket.size)[::-1]))


def _read_cache(path: Path, target_ids: list[int]) -> list[DockingResult] | None:
    try:
        with np.load(path) as stored:
            if sorted(int(t) for t in stored["target_ids"]) != sorted(target_ids):
                return None
            return [
                DockingResult(
                    target_id=int(stored["target_ids"][index]),
                    affinity=float(stored["affinities"][index]),
                    raw_energy=float(stored["raw_energies"][index]),
                    conformer_index=int(stored["conformer_indices"][index]),
                    coords=stored["coords"][index],
                )
                for index in range(len(stored["target_ids"]))
            ]
    except Exception:
        # Deliberately broad: a truncated npz raises zipfile.BadZipFile, which
        # is not an OSError. Any unreadable cache should be re-docked, never
        # crash the run.
        return None


def _write_cache(path: Path, results: list[DockingResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        target_ids=np.array([r.target_id for r in results]),
        affinities=np.array([r.affinity for r in results]),
        raw_energies=np.array([r.raw_energy for r in results]),
        conformer_indices=np.array([r.conformer_index for r in results]),
        coords=np.stack([r.coords for r in results]),
    )
    temporary.replace(path)  # atomic, so an interrupted run leaves no rubble


__all__ = [
    "DockingConfig",
    "DockingResult",
    "LigandError",
    "TARGET_IDS",
    "dock_molecule",
    "get_grids",
    "load_targets",
]
