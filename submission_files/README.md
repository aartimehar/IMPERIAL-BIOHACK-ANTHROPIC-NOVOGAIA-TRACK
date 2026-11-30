# Your answers go in this folder

**See `example_submission_files/` for a filled-in example**, including a three-panel image and the three spectrum IDs it produces.

**No internet lookups at run time.** Running on remote compute is fine e.g. Modal, etc... Asking the internet a question is not: no database queries, no web search, no handing an image to a general-purpose model or agent. We will run your pipeline on a few spectra ourselves to check it works.

| File | What it holds |
| --- | --- |
| `spectra.mgf` | the spectra you extracted from the images |
| `structures.csv` | which molecule each spectrum is |
| `targets.csv` | which spectrum holds the binder of each protein |
| `poses/target_<n>.sdf` | your docked pose. Optional. |
| `proposal.md` | draft notes for the "what if there were no library?" part of your pitch. Optional file. |

**Every file keys on the spectrum ID, and the spectrum ID is the image's file name, without its extension.** `0578.png` is spectrum `0578`; so is `0578.jpg`, since some images are JPEG.

If an image holds several stacked panels, each panel is its own spectrum: `0578.png` gives you `0578a`, `0578b`, `0578c`, lettered top panel first. The letters are printed on the image.

## spectra.mgf

One `BEGIN IONS` / `END IONS` block per spectrum, `TITLE=` the spectrum ID, then the peaks as `m/z intensity` pairs. This file is where the peak marks come from, and it is the only file they come from.

Add whatever metadata you could read off the picture — precursor, charge, polarity, adduct, collision energy, instrument — as ordinary MGF header lines inside the block.

**The metadata is scored**, as part of the 35% for reading the images, because reading the header off a figure is reading the figure. Most of that 35% is the peaks; a small part of it is the header.

**Only fields that were actually printed on your picture count.** We know exactly what each figure shows, because we drew it, and nothing else is scored for you or against you. A field that is not on the page is not an answer you are missing — leave it out. Getting one wrong costs only that field's share.

Only peaks that were actually drawn inside the plotted axis are scored, so nothing is expected of you that is not on the page.

## structures.csv

`spectrum_id, smiles, inchikey14`

Give either column, or both. Both blank means "no call".

**A wrong guess costs nothing, so guess.** If you have a candidate, put it down. That includes a molecule you found among the 1,500 structures in `data/candidates/` rather than in the spectral library — some of the answers are not in the library at all, and naming one of those earns exactly what naming a library hit earns. Leave a row blank only when you genuinely have nothing.

## targets.csv

`target_id, spectrum_id, rank`

`target_id` is 1 to 5, matching the PDB files in `data/proteins/`. `rank` is your confidence order, 1 being your best guess.

**At most three guesses per target.** Submit more and that target scores zero. That cap is the only thing limiting guessing.

Rank 1 is worth double a rank 2 or 3. A wrong guess costs nothing, so a second and third guess are free: use them when you are not sure.

## poses/

`target_1.sdf` to `target_5.sdf`, each the binder docked into that protein, in the same coordinate frame as the PDB file you were given. Scored on how close it sits to the real pose, and only where you named the right spectrum.

## proposal.md

The one part of this that is not about our data. We give you a spectral library; real discovery usually has none. The file asks what you would do about a molecule with no reference spectrum, and then about one that is not in any structure database either.

**You present this rather than submit it** — a slide or two in your pitch. The file is just somewhere to draft it, and you do not have to use it. Judged on thinking, not code; nothing in it needs implementing.
