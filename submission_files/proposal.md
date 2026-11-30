# Finding a molecule nobody has seen before

Everything we built leans on a reference of some kind. Library search needs
a spectrum of the compound; the candidate fallback needs the structure to
be on a list, even without a spectrum. Real discovery often has neither.
This is what we would do then.

It is worth separating two cases, because they are not equally hard.

## Case 1 — no spectrum, but the structure exists somewhere

We already handle this, and it accounts for 516 of our 2,000 answers. With
no spectrum to compare against, the evidence has to come from the structure
itself: take the precursor mass, work out which candidate structures could
produce it under each plausible adduct, break their bonds computationally,
and ask which one's fragments account for the peaks we actually see.

The limitation is that we predict fragments by cutting one or two single
bonds. That reproduces much of what collision-induced dissociation does,
but not rearrangements, and it predicts nothing about intensity. A fragment
that should dominate and one that should barely appear score the same.

## Case 2 — no spectrum and no structure

Here nothing can be looked up and the structure has to be reasoned out from
the spectrum. Four stages, roughly in order of how firm the ground is.

**Pin down the molecular formula first.** This is the one step we can do
almost exactly, and everything after it depends on getting it right. Our
own measurements make the case: a peak whose m/z is printed on the figure
is accurate to 0.0001 Da, which at a few hundred Daltons is well under one
part per million. At that accuracy only a handful of elemental
compositions fit a given mass, and the isotope pattern — the relative
heights of the M, M+1 and M+2 peaks — narrows it further, since chlorine,
bromine and sulfur each leave an unmistakable signature. Ring-plus-double-
bond equivalents then rule out formulas that cannot correspond to a real
molecule.

**Turn the peaks into a fragment tree.** Each fragment is a sub-formula of
the parent, so every peak can be assigned the compositions that fit both
its own mass and its parent's atoms. The differences between peaks are more
informative than the peaks themselves: a gap of 162.053 is a hexose,
176.032 a glucuronide, 18.011 a lost water. A consistent tree — where every
fragment's formula is contained in its parent's, and every edge is a
chemically sensible loss — is strong evidence for the formula and starts to
say how the molecule is put together. This is the principle behind SIRIUS
and CSI:FingerID, and it is the part we would build first.

**Go from substructures to structures.** The losses name fragments of the
molecule, not the molecule. From the formula and the inferred substructures
we would enumerate structures that are consistent with both, score each by
how well its predicted fragmentation reproduces the observed spectrum, and
keep a ranked shortlist rather than a single answer. Expect an honest
output to be "one of these five scaffolds", and expect it to be wrong
sometimes.

**Use the biology as independent evidence.** This is the part a pure
spectrometry pipeline misses, and in this challenge it is free. We already
know which protein the compound binds, and we have the binding pocket. A
proposed structure that cannot physically occupy that pocket is wrong,
whatever its spectrum says. Docking each shortlisted structure and
discarding the ones that do not fit is a filter that costs nothing extra
and is completely independent of the mass spectrometry — which is exactly
what makes it worth having.

## What we would do first

Formula determination, because it is nearly exact, it is cheap, and every
later stage is built on it. Then the fragment tree, which is where most of
the structural information in an MS/MS spectrum actually lives.

## Where it stops

De novo elucidation from MS/MS alone does not reliably give a single
structure, and claiming otherwise would be dishonest. Stereochemistry is
essentially invisible to mass spectrometry, and isomers that fragment
alike cannot be told apart. The realistic output is a ranked shortlist with
a stated confidence — which is the right answer to hand a chemist, because
the next step is NMR or a synthesised standard, and a shortlist tells them
what to make.
