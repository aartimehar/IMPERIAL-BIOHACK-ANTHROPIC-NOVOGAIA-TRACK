# Licence and attribution

**Short version:** the spectra come from a public library called Spectraverse, credited below. Use them for the challenge; please do not republish them or the images.

## The data we gave you

The spectra in `data/ms_database/` and the spectra behind the images in `data/spectra_images/` are derived from **Spectraverse**:

> Gupta, V.; Qiang, H.; Chung, H.-H.; Herbst, E.; Skinnider, M. *Comprehensive curation and harmonization of small molecule MS/MS libraries in Spectraverse*, v1.0.1, Zenodo, 2025. DOI: [10.5281/zenodo.17870921](https://doi.org/10.5281/zenodo.17870921)
>
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

See also Gupta et al., *Analytical Chemistry* 2026, 98(5), DOI [10.1021/acs.analchem.5c06256](https://doi.org/10.1021/acs.analchem.5c06256).

**Changes we made.** We selected a subset of the spectra and shuffled them, replaced the record identifiers with an opaque sequence of our own, and excluded the sub-libraries whose terms do not permit redistribution here. The figures in `data/spectra_images/` were rendered by us from Spectraverse peak lists; they are new images, not copied from any publication, and are likewise CC BY 4.0 attributed as above.

Spectraverse aggregates spectra from GNPS, MSnLib, MS-DIAL, MoNA, RIKEN, MassBank and a number of individual publications. The `SOURCE` field on each record tells you which. Those upstream sources carry their own terms.

## What you may do with it

CC BY 4.0, so: use it, modify it, build on it, including commercially — provided you credit the authors above and say what you changed.

**We are not adding any conditions of our own**. The request below is a request, not a licence term.

## The obvious thing we have just told you

Naming the source means telling you where the answers live. Spectraverse is public, you can download it, and with enough effort you could look up the records behind our images instead of reading the images.

**So, plainly: we read the code when we judge.** Every submission is a repository we clone and run, and we look at how the answers were produced, not just whether they are right. A pipeline that extracts peaks from images looks nothing like one that looks up a public database, and the difference is not subtle in code.

## Please do not republish the data — including the images

**This covers the spectrum images as much as the library.** `data/spectra_images/` is not a free-standing pile of pictures: every image is a rendering of a real spectrum from a real library, so publishing the images republishes that data in another form. T

We are handing you a 400 MB slice of someone else's library so you can do the challenge. Putting it back on the public internet — in a GitHub repo, a dataset upload, a model card, a Hugging Face dataset — will muddy the provenance the authors went to some trouble to establish.

`.gitignore` and `CLAUDE.md` in this repository are set up to keep it out of your commits. Please leave them that way. Your own code is yours to publish however you like.

**So that you can still show your work publicly:** after the event we will release the code that builds this bundle from Spectraverse. You will be able to put a repository on GitHub that contains your pipeline and a script anyone can run to regenerate the inputs for themselves, having downloaded Spectraverse directly from Zenodo. Your work stays reproducible and demonstrable.

Two things that catch people out, because a `.gitignore` alone does not stop them:

- **Committed notebook outputs** embed peak lists and rendered spectra in the `.ipynb` file itself.
- **Derived files** — extracted peak lists, cached subsets, `.parquet`, `.npy`, saved plots — are the data in another shape. Keep them in `data/`, `cache/` or `outputs/`, which are all ignored.

## Everything else

The protein structures in `data/proteins/` come from the RCSB Protein Data Bank and are in the public domain. The template code, the scoring rules and the challenge design are ours and you may do as you like with them.
