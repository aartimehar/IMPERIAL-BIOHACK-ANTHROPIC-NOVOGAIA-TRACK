# Rules for agents working in this repository

**Never commit anything under `data/`, and never push it anywhere public.**

That folder holds a third-party spectral library and the challenge images. They are ours to lend, not to republish.

**The images count.** Each one is a rendering of a real spectrum from that library, so publishing a spectrum image republishes the data. This includes pasting one into a README or a write-up. If you need an example figure to show, use `submission_files/example_submission_files/example_spectra/` — those are invented and safe to share. `.gitignore` already excludes them — do not remove those lines, do not add exceptions, and do not use `git add -f` on anything inside `data/`.

This catches people out in two ways that a `.gitignore` on its own does not stop:

- **Notebook outputs.** A committed `.ipynb` embeds peak lists, structures and rendered spectra in its JSON, which sails straight past any ignore rule. Clear outputs before committing.
- **Derived files.** Extracted peak lists, cached subsets, `.parquet`, `.npy`, plots of the data — these are the data too. Keep them under `data/`, `cache/` or `outputs/`, all of which are ignored.

If data is committed by accident, say so rather than quietly running `git rm --cached` — that leaves the file in history and in every fork.

Your own code, under `src/` and `submission_files/`, is yours to publish.
