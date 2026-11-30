# Matching binders to proteins, and docking them

Notes on `src/biohack/bind/`. What it does, why it is built this way, and where
it is weak.

## The problem

Five proteins, each bound by one molecule hidden somewhere in the spectrum pile.
We are handed the binding sites — `data/proteins/pockets.csv` gives a centre and
a box size for each target — so there is no pocket finding to do. The job is to
take the molecules the identification step produced, work out which one goes
with which protein, and put it in the right place in the right orientation.

Worth 10% for the matching and 5% for the pose.

## Why we wrote the docking engine

The obvious move is AutoDock Vina or smina. We did not, for a boring reason that
turned out to matter: PyPI's `vina` package ships wheels for linux x86-64 only,
and building it from source needs Boost and SWIG and fails against a current
Boost anyway, because the build forces `-std=c++11` and Boost 1.92 needs newer.
smina is not on PyPI at all.

The organisers run our pipeline themselves. A dependency that installs on some
machines is a dependency that fails on theirs, and "download a binary at run
time" is both fragile and against the offline rule. So the scoring function and
the search are ours, in NumPy, with RDKit for chemistry and SciPy for the
optimiser and the spatial queries. It installs wherever `uv sync` works.

The scoring function itself is not ours: it is Vina's, re-implemented. That is a
deliberate choice over inventing one. It is published, it is simple enough to
write down in twenty lines, and it has been validated against thousands of
complexes by people with more than a weekend.

## How it works

### Receptors (`receptor.py`)

The PDB is parsed by column — that is all the format guarantees — keeping one
altloc and dropping hydrogens. Two decisions:

**What to keep.** Protein always. Waters and crystallisation additives
(glycerol, formate, sulfate, chloride) are dropped: they are artefacts of how
the crystal was grown. Cofactors and metals are kept. NADPH fills half of target
1's cleft and the ligand has to dock around it; deleting it would invent space
that does not exist. We checked the cost of this before committing to it — the
cofactors remove between 1% and 5% of the free volume inside each box, so they
narrow the site without blocking it.

**Typing without hydrogens.** Crystal structures have no hydrogens, so
donor/acceptor character is inferred. Oxygens accept, and also donate if they
are a serine, threonine or tyrosine hydroxyl. A carbon is hydrophobic unless it
has an N or O within bonding distance — a geometric rule rather than a lookup
table, so it works on cofactors too.

Nitrogen needs more care than it first appears. Almost every protein nitrogen
*donates*, but hardly any **accept**: the backbone nitrogen is an amide, lysine
and arginine are protonated, asparagine, glutamine and tryptophan are amide or
pyrrole-like. Only the histidine ring nitrogens have a free lone pair. Marking
them all acceptors — which we did at first — hands the heaviest-weighted term
in the scoring function to contacts that would not make a hydrogen bond, and
systematically over-scores amine- and amide-rich ligands. On the ligand side we
have the molecular graph, so the same question is answered exactly: a nitrogen
accepts unless it is positively charged, conjugated into a carbonyl or
sulfonyl, or part of an aromatic sextet.

### The scoring function (`scoring.py`)

Vina's five terms, over heavy-atom pairs, as a function of surface distance
`s = r_ij - R_i - R_j`: two gaussians, a repulsion, a hydrophobic contact term
and a hydrogen-bond term, summed and then divided by `1 + 0.0586 * N_rot`.

Because the receptor is rigid, all of its contribution can be precomputed. We
build one grid per ligand atom type — twelve of them, fixed up front so the maps
are built once per target and reused — holding the energy a single atom of that
type would feel at each point. Scoring a pose is then a trilinear interpolation
per atom instead of a neighbour search, which is the difference between this
being feasible in Python and not.

The grid is checked against the pairwise sum it stands in for, and the error is
checked to fall as the fourth power of the spacing, which is the signature of
correct trilinear interpolation. A map built with the wrong radius would pass a
tolerance test and fail that one. A separate test pins the edges: the position
clamp and the base-index clamp are one apart, and conflating them made the
outermost cell of every box unreachable while charging an out-of-box penalty
for being inside it.

### The search (`search.py`, `torsions.py`)

Two stages.

**Rigid.** RDKit generates conformers; each is searched over position and
orientation only. Six variables, well conditioned, cheap. Each conformer gets a
Metropolis chain where every trial move ends in an L-BFGS-B minimisation, and a
quarter of the trial moves are a fresh random placement rather than a nudge.
Those restarts matter more than anything else in the search: without them a
large ligand random-walks and never finds the far side of the box. On our
hardest validation case the chain reached −8.1 without restarts and −26.9 with
them, for the same budget.

Every trial pose is relaxed twice and the better result kept: once straight
down the real energy surface, and once via a softened steric wall at quarter
weight. This is why the grids keep the repulsion on its own stack rather than
folded in with everything else.

The soft route exists because of a specific failure we measured rather than
guessed: put a generated conformer 1.0 Å off the bound shape into its crystal
pose and it scores −0.7, because it clips the protein, so it is discarded long
before anything can relax it — yet relaxing it reaches −11.3 *without moving*.

Doing it twice, rather than just softening, is also measured. Softening the
search itself fails in the opposite direction: the soft surface has its minima
*inside* the protein, so the ligand slides in and the real site stops being a
minimum at all. Our large validation case went from −26.9 to −9.7 that way, and
the other case needs the soft route to work. The two failures are not a
trade-off to tune between — the comparison is made on the real function, so
taking the better of the two routes cannot be worse than either.

**Refinement.** The shortlist is then re-minimised at full repulsion, with the
rotatable bonds free if the molecule has any. Two things make this necessary
rather than optional. The softening has to be paid back: a placement that was
allowed to clip the protein either settles out of the clash here or loses to one
that never clashed — and that applies to rigid molecules too, which is a
mistake we made and a test now guards. And rigid-conformer docking cannot adjust
a shape, only choose one, so without this stage a conformer that is nearly right
can never become right. Vina's intramolecular term is included here so a
molecule cannot win by folding through itself.

"Rotatable" means single, acyclic, not an amide, with at least two heavy atoms
on each side. The last condition drops methyls and hydroxyls, which only move
hydrogens the scoring function cannot see.

Gradients are finite differences, but all the nudged poses are scored in a
single batched interpolation, so a gradient costs one pass rather than one per
variable.

### Ranking (`report.py`)

Sorting by docking score would get two things wrong.

**Size bias.** Vina's affinity grows with heavy atom count, so the biggest
molecule tends to win every pocket. We therefore score a molecule on a target
using both its affinity and its *preference* for that target over its own
average — which is closer to the question being asked, since every one of these
molecules binds something.

**One binder each.** The brief says five molecules, one per protein, so the
rank-1 answers should be a one-to-one matching. We solve for the best matching
over all five targets at once with the Hungarian algorithm rather than letting
one promiscuous molecule take every first place. The task asks us to sanity-check
that the five targets do not all pick the same molecule; this makes that
impossible by construction, and the check is still there as a test.

Ranks 2 and 3 are free — a wrong guess costs nothing and three is the cap — so
they are always filled. They prefer molecules not already spoken for by another
target. The exception is a molecule identified from several spectra: if we
cannot tell which picture it came from, those alternatives are far better guesses
than the next molecule down, and they take the free slots first.

## Validation

There is no answer key, so the only ground truth available locally is the
cofactors already bound in two of the PDB files. We remove one, dock it back,
and measure the symmetry-corrected RMSD from where crystallography put it.
`biohack-bind redock` runs this.

Rigid mode starts from the crystal conformer and searches only where to put it,
so it tests the scoring function and the placement search. Full mode throws the
crystal geometry away and rebuilds from SMILES, exactly as a real run does.

Measured on this machine (`uv run biohack-bind redock`, seed 20261129):

| Cofactor | Target | Heavy atoms | Torsions | Mode | RMSD | Score |
| --- | --- | --- | --- | --- | --- | --- |
| NDP (NADPH) | 1 | 48 | 13 | rigid | **0.15 Å** | −15.18 |
| NDP (NADPH) | 1 | 48 | 13 | full | 13.3 Å | −11.60 |
| HH2 | 2 | 22 | 5 | rigid | **0.16 Å** | −11.48 |
| HH2 | 2 | 22 | 5 | full | 6.9 Å | −9.17 |

Two defects had to be fixed before these numbers meant anything, and both are
worth recording because neither was in the search.

**The placement stage scored soft poses hard.** It ranks against a softened
steric wall, so its poses sit slightly inside the protein, and nothing
re-minimised the result at full strength unless the molecule had a rotatable
bond. A clash was being reported as an answer. An earlier revision of this
note reported 0.33 Å and a *positive* score of +4.92 for HH2 rigid, and read
the latter as a receptor-preparation problem. It was not.

**The cofactor itself was the wrong molecule.** A PDB file records which atoms
are bonded but not the bond orders, so a cofactor read straight out of one has
every bond single: an aromatic pterin ring system comes back saturated and
puckered, with the wrong shape, the wrong rigidity and the wrong atom types.
Bond orders are now taken from the known structure of each cofactor and only
the orders — the crystal coordinates are untouched. The RMSD comparison also
matched the rebuilt molecule onto the crystal one atom by atom, which fails
outright when the two are written as different tautomers; both are now compared
as bare skeletons, elements and connectivity, which is what a positional RMSD
needs.

This second fix barely moves the headline numbers, and that is the point: it
makes them numbers *about the real cofactor*. The 9.1 Å this note previously
reported for NDP full was a faithful measurement of a molecule that does not
exist.

**Rigid mode** passes on both cofactors. That is the result that says the
energy landscape and the optimiser are right, and it is the reason to trust a
pose this engine produces at all.

**Full mode** fails on both, and it is worth being precise about why, because
"the search is not good enough" would be the wrong lesson.

For HH2 we traced it. The conformer generator is not the problem: its best
conformer is 1.0 Å from the bound shape. The search is not the problem either.
Place that conformer in the crystal pose and refine it, and it settles at −11.3
while *staying* at 1.1 Å — the right answer is reachable and the optimiser
reaches it. But the pose the search prefers, 7 Å away, scores −12.6. The
scoring function simply likes the wrong site about 1.3 kcal/mol more than the
right one. No amount of searching fixes being told the wrong thing, and we
stopped tuning the search once we could show that.

NDP is the harder case and fails one step earlier. With the bond orders right
its closest generated conformer is 2.0 Å from the bound shape, not 1.0 Å, so
for NDP the conformer set really is part of the problem as well — thirteen
rotatable bonds is more than thirty-two conformers can cover.

That is a known characteristic of empirical scoring functions on large, floppy,
highly polar ligands in solvent-exposed sites, which is exactly what both of
these are. They are the worst case for this method and well outside what we
actually have to dock: the candidate set tops out at 13 torsions with a median
of 5, and at 48 heavy atoms with a median of 22. So these numbers are a floor
rather than an expectation. They are also the only honest evidence we have, and
what they support most strongly is ranking molecules against each other — which
is what `targets.csv` needs — rather than every submitted pose being close to
the truth.

## Known weaknesses

- **The receptor is rigid.** No induced fit. Standard for docking at this speed,
  and wrong whenever the real site reorganises around the ligand.
- **Scoring is not affinity.** Vina's function ranks well and predicts badly.
  Treat the numbers as an ordering, not as binding constants.
- **No protonation or tautomer handling.** Molecules are docked as the SMILES
  writes them. A carboxylic acid that is really a carboxylate is typed as the
  acid.
- **Conformers are generated once, in vacuum.** A bound conformation that ETKDG
  does not produce can only be reached if the flexible stage can bend into it
  from something nearby.
- **Very flexible molecules degrade.** Cost grows with the torsion count and so
  does the chance of missing the global minimum.
- **The scoring function can prefer the wrong site outright.** Measured, not
  feared: see the validation section. When that happens the search finds the
  wrong pose faithfully and nothing downstream can tell.
- **We take the best-scoring pose, not the most reproducible one.** Docking
  programs usually cluster their top poses and prefer a populated cluster over
  a lone low score, because the best score is the noisier signal. We keep
  several distinct minima per conformer already, so the clustering is a short
  step from here; we did not take it because our two validation cases are
  scoring-limited and could not have told us whether it helped.

## What we would do with another week

Rescore the top poses with something better than the function used to find them —
even a simple consensus over several scoring functions is a known improvement on
any single one. Dock the same molecule from independent seeds and keep the ones
that agree, since reproducibility across runs correlates with being right. And
use the assay itself: we are told the extract binds all five proteins, so the
answer is a consistent assignment of five molecules to five proteins, which is
more information than five independent rankings.
