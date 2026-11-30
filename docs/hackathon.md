# IMPERIAL BIOHACK × ANTHROPIC · NOVOGAIA TRACK

**Needles in a Haystack: discovering new antibiotics from nature.**

A pipeline that reads mass-spectrum *images*, turns them back into peak lists, identifies the molecule behind each spectrum, and docks the candidates against five protein targets to find the binders. It comes with a browser-based viewer that walks through every stage.

Maintained by Aarti Meharchandani.

> **Not included:** the challenge data (`data/`) and the generated submission outputs (`submission_files/spectra.mgf`, `structures.csv`, `targets.csv`, `poses/`). They are derived from a third-party spectral library that may not be republished; see [LICENCE.md](LICENCE.md). Run the pipeline under [How to reproduce our submission](#how-to-reproduce-our-submission) to regenerate them locally.

## Credits

This project began at Imperial BioHack 2026 as a team effort. The original pipeline (extraction, identification and docking) was largely written by **Anant Jain**, with contributions from **Arnav Gupta**, **Starlink-FTC** and **Aarti Meharchandani** (pipeline viewer, demo and pitch). This repository continues that work from a single snapshot of the team repository, so the earlier per-commit history is not carried over.

The challenge brief, template and data were provided by the Imperial BioHack × Anthropic Novogaia track organisers. The original brief follows.

---

## The brief

This repository is your starting point and your submission. Build in it and hand it back.

## The challenge

You're a researcher discovering new antibiotics from nature.

You've run an assay of a natural extract against five known proteins, and you can conclude it contains bioactive compounds that bind to them.

You send the extract off to a collaborator to get the mass spectra. However, your collaborator sends them back to you as a pile of images, and is no longer answering their emails.

**Your task:** work out which compound each spectrum corresponds to, and then which spectrum contains the molecule that binds to each protein.

Some of these compounds have spectra in the reference library. Others only match to molecules we have no spectra for.

## What you are given

| Folder | What is in it |
| --- | --- |
| `data/spectra_images/` | About 1,500 images of MS/MS spectra. Pictures, not data. Some hold several stacked panels. |
| `data/ms_database/` | A reference library of spectra with their structures. |
| `data/proteins/` | Five protein receptors, `target_1.pdb` to `target_5.pdb`, with `pockets.csv` giving the binding site of each. |
| `data/candidates/` | 1,500 candidate structures with no spectra attached. |

**Please do not upload the data provided to a public repository**, such as GitHub. We will provide the code to regenerate it from the source after the hack for you to ship with your repos. `.gitignore` already excludes `data/`; please leave those lines alone.

## What you have to find

Five molecules are hidden in the image pile. Each one binds one of the five proteins.

**Answer with spectrum IDs.**

**The spectrum ID is the image's file name**: `0578.png` is spectrum `0578`, and so is `0578.jpg`. Where an image holds several stacked panels, each panel is a separate spectrum — `0578a`, `0578b`, `0578c`, counting from the top panel down, with the letters printed on the image.

## Information

**1. No internet lookups at run time.** Running on remote compute is fine e.g. Modal, etc... Asking the internet a question is not: no database queries, no web search, no handing an image to a general-purpose model or agent.

After submission we will run your pipeline on a few spectra ourselves to check it works.

**2. You should build your own way of getting peaks out of an image.** 

**3. Where this data comes from**

The spectra are drawn from a public spectral library, credited in `LICENCE.md`. So, **you now know where the answers live. We know you know. Please do not go and fetch them.**

**4. Looking up a protein's known binders is not an answer.** You could read the five PDB files, work out what each protein is, and look up a molecule already known to bind it. We ask for the **spectrum ID** of the picture it came from, so you still have to find it in the pile.

**5. No pre-packaged spectrum-to-structure agents.** Named examples: the Google Antigravity mass spectrometry skills, and the Coley group's `msms-structure-elucidation.skills`. The underlying tools those wrap are fair game.

## Running and submitting

This is a `uv` project. Use `uv`.

```bash
uv sync                    # create the environment
uv add <package>           # add a dependency; this updates pyproject.toml
uv run python -m biohack   # run your code
```

Put your code under `src/biohack/`. Put your answers in `submission_files/`. A filled-in example is in `submission_files/example_submission_files/`.

| File | Format |
| --- | --- |
| `spectra.mgf` | the spectra and metadata you extracted, one block per spectrum, `TITLE=` the spectrum ID |
| `structures.csv` | `spectrum_id, smiles, inchikey14` — either column may be blank |
| `targets.csv` | `target_id, spectrum_id, rank` — which spectrum holds the binder of each protein, up to three guesses per protein (rank your guesses)|
| `poses/target_<n>.sdf` | the docked binder, in the frame of `data/proteins/target_<n>.pdb`. Optional. |
| `proposal.md` | optional notes for yourself; nothing is scored from it |

**On `spectra.mgf`.** Give us spectra, not just peak lists — MGF is the format the rest of the field uses, and it is what you would feed to any downstream tool anyway. Alongside the peaks, record whatever metadata you managed to read off the picture: precursor mass, charge, polarity, adduct, collision energy, instrument etc...

**The metadata is scored**, as part of the 35% for reading the images. Most of that 35% is the peaks and a small part of it is the header. **Only fields that were actually printed on your picture count - Leave a field out if it is not on the picture.**

Make sure to add to this README, under the line below, the commands that reproduce your `submission_files/` from a clean checkout. Keep it short. We will run them on a few spectra to check your pipeline works.

Hand back the whole repository (minus /data) as a zip, including `pyproject.toml` and `uv.lock` so the environment can be rebuilt exactly, **and a two-minute video**. Both are due at **12:00 on Sunday 29 November**.

**What goes in the video:** how you tackled each part — images, molecules, binders — and what you would do if no spectral or molecular database existed (i.e. how you would work out the structure of a never-before-seen molecule from its spectrum). 

## How you are scored

Three quarters of the marks are automatic, from the files in `submission_files/`:

| What | Weight |
| --- | --- |
| Peaks and metadata read off the images | 35% |
| Molecules identified | 25% |
| Binders matched to proteins | 10% |
| Docked pose | 5% |

The remaining 25% is judged by hand from the repository and the video, in four equal parts: approach, presentation, code quality, reproducibility.

**The top three teams then pitch, live, for three minutes.** Teach us your approach, show it working, say where you would take it next, and answer how you would handle a molecule with no library spectrum, no database entry, never seen before — how would you find it? 

**Prizes:** £1,000 grand prize, £500 runner-up. Everyone who takes this track gets strong preference for Novogaia internships next year.

---

## How to reproduce our submission

### Setup

Three things are needed: [uv](https://docs.astral.sh/uv/), the challenge data, and
Tesseract. Tesseract is the local OCR program that reads the numbers off each figure. It
is a system program, not a Python package, so `uv sync` cannot install it.

```bash
# 1. Tesseract 5 (we used 5.4.0). Pick the line for your system.
winget install UB-Mannheim.TesseractOCR      # Windows
brew install tesseract                       # macOS
sudo apt-get install tesseract-ocr           # Debian / Ubuntu

# 2. The data: copy the template's data/ folder into the repository root, so that
#    data/spectra_images/ and data/ms_database/library.mgf exist.

# 3. The Python environment, exactly as locked in uv.lock.
uv sync
```

The extractor looks for `tesseract` on `PATH`, then in the default install folders. If
yours is somewhere else, set `TESSERACT_CMD` to its full path. Every command stops with
a clear message if Tesseract cannot be found.

### Reproduce

Run everything from the repository root. Nothing uses the network.

Everything below, in order, with the format check at the end:

```bash
./run_submission.sh
```

Or stage by stage:

```bash
# A few images, to check the pipeline works (a few seconds each):
uv run biohack-extract data/spectra_images/0001.png data/spectra_images/0002.jpg --output outputs/check.mgf

# Every image -> submission_files/spectra.mgf (under half an hour with 8 workers on a laptop):
uv run biohack-extract

# Every extracted spectrum -> submission_files/structures.csv:
uv run biohack-identify

# Those molecules against the five proteins -> submission_files/targets.csv
# and submission_files/poses/target_<n>.sdf:
uv run biohack-bind run

# Check the four files are in the shape the brief asks for:
uv run biohack-check
```

`uv run python -m biohack` lists these three stages, and `uv run python -m biohack all`
runs them in order.

On one machine the same images always give the same MGF, byte for byte, whatever the
number of worker processes. To compare a few spectra with our submission, extract them as
in the first command and compare the blocks with the same `TITLE=` in
`submission_files/spectra.mgf`.

Between machines expect small differences, not an exact match. We re-ran the whole image
set on a second machine (Windows, Tesseract 5.4.0) and compared it with the submitted
file: 1,673 of 2,000 spectra were identical and 96.1% of the submitted peaks were
reproduced within 0.01 Da. Most of the rest are unlabelled peaks whose mass moved by less
than 0.1 Da. The likely cause is the OCR build: Tesseract is the one dependency `uv.lock`
cannot pin, and one label read differently shifts the axis calibration for that figure.

### What each stage does

| Stage | Command | Reads | Writes |
| --- | --- | --- | --- |
| 1. Images to spectra | `uv run biohack-extract` | `data/spectra_images/` | `submission_files/spectra.mgf` |
| 2. Spectra to molecules | `uv run biohack-identify` | `submission_files/spectra.mgf`, `data/ms_database/library.mgf`, `data/candidates/candidates.csv` | `submission_files/structures.csv` |
| 3. Molecules to binders | `uv run biohack-bind run` | `submission_files/structures.csv`, `data/proteins/` | `submission_files/targets.csv`, `submission_files/poses/` |
| Validation of stage 1 | `uv run biohack-validate` | `data/ms_database/library.mgf` | `docs/validation.md` |
| Check of stage 2 | `uv run biohack-identify --evaluate` | `data/ms_database/library.mgf` | accuracy on held-out library spectra, printed |
| Confidence tiers | `uv run biohack-identify --calibrate` | `data/ms_database/library.mgf`, `data/candidates/` | how often each tier is right, `outputs/confidence.json` |
| No-database formulas | `uv run python -m biohack.identify.denovo --evaluate` | `data/ms_database/library.mgf` | how often the true formula ranks first, `outputs/denovo_eval.json` |
| Check of stage 3 | `uv run biohack-bind redock` | `data/proteins/` | the engine re-docking known cofactors, printed |
| Submission format check | `uv run biohack-check` | `submission_files/`, `data/proteins/pockets.csv` | pass/fail per rule, printed; non-zero exit on failure |
| Accuracy of stage 1 | `uv run biohack-audit` | `submission_files/spectra.mgf`, `data/ms_database/library.mgf` | peak accuracy against confident library matches, printed |

**1. Images to spectra** (`src/biohack/extract/`). For each image: find the axes and split
stacked figures into panels (`0578a`, `0578b`, ...); read the tick numbers to map pixel
columns to m/z; find the sticks and measure their heights; read the peak labels by OCR and
give each labelled stick the mass printed on its label; parse the header text into MGF
fields, writing only the fields the figure prints. Design notes are in
[docs/image_survey.md](docs/image_survey.md).

Options: `--image-dir`, `--output`, `--workers` (default: up to 8; lower it if memory is
short, since the largest images are over 20 megapixels).

**2. Spectra to molecules** (`src/biohack/identify/`). Each extracted spectrum is searched
against the reference library first. When no library spectrum matches convincingly, the
structures in `data/candidates/` are tried instead, by predicting their fragments. The
library index is built on the first run and cached afterwards.

**3. Molecules to binders** (`src/biohack/bind/`). Each identified molecule is docked into
each of the five binding pockets given in `data/proteins/pockets.csv`, and the best
scoring spectrum for each protein becomes that protein's answer. The docking engine is
our own, so there is no external binary to install and the stage runs anywhere the rest
of the pipeline does. Grid maps and per-molecule results are cached under `cache/`, so a
second run is fast and an interrupted one resumes where it stopped. Design notes are in
[docs/docking_design.md](docs/docking_design.md).

```bash
uv run biohack-bind prepare   # show what was kept from each PDB, build the grids
uv run biohack-bind redock    # check the engine by re-docking the bound cofactors
uv run pytest                 # unit tests; needs no data/
```

**Validation** (`src/biohack/validate/`). The challenge images have no answers, so this
renders figures of its own from library spectra, in the same plot styles, runs stage 1 on
them and scores the result against what was drawn. Results and method are in
[docs/validation.md](docs/validation.md). The command regenerates that
file; the figures it renders go to `cache/validation/`, which git ignores.

```bash
uv run biohack-validate                # the full report (400 figures)
uv run biohack-validate --figures 40   # a quick check
```

### Pipeline viewer (front end)

```bash
uv run python -m biohack.web.poses   # optional: dock ranks 2 and 3 for the 3D view (outputs/poses/)
uv run biohack-web --open            # http://127.0.0.1:8000, local only, no network calls
```

A local website that runs each stage on any image you pick and shows its working: the panels, ticks and sticks found (drawn over the image), the m/z calibration and label residuals, the extracted peaks and MGF block, the library hits with a mirror plot, the candidate scores and the final decision, and the binder guesses per protein. Images and results are read from `data/` and `submission_files/` at request time, so the site's own files contain no data. Use the "Invented example spectra" source for screenshots or demos.

Every answer also gets a **confidence tier** (High, Medium or Low), shown in the Overview, in the image list and on each identification. The tier depends only on the route that won, its score and whether the precursor was printed (`src/biohack/identify/confidence.py`). Each tier's hit rate is measured on 660 held-out trials: High is right 80% of the time, Medium 67%, Low 21%. `biohack-identify` writes each answer's route, score and tier to `outputs/identifications.csv` next to `structures.csv`; the calibration writes `outputs/confidence.json`. For each spectrum, stage 4 also shows *why this structure*: which predicted fragment of the answer accounts for which peak. Stage 5, *without any database*, lists the molecular formulas that fit the precursor and its fragments (`src/biohack/identify/denovo.py`). On 189 held-out library spectra the true formula ranks first 53% of the time and in the top five 73%.

**Try your own figure.** The explorer has an upload button, and you can drop a PNG or JPEG anywhere on it. The image goes through exactly the same extractor and identifier as the challenge images; it is written to `outputs/uploads/`, which is git-ignored, and nothing is uploaded anywhere. The example figures are extracted in the background when the server starts, so the demo opens instantly.

The Binders tab shows each protein's three guesses docked in its pocket, in a small 3D viewer (drag to rotate, scroll to zoom, click a guess to highlight it). Rank 1 is the submitted `poses/target_<n>.sdf`. The submission keeps no poses for ranks 2 and 3, so `biohack.web.poses` re-docks them with exactly the settings `biohack-bind run` uses. It reuses `cache/bind/`; the first run builds the grid maps, about 13 minutes on a laptop, then roughly a minute per molecule. Re-docking on another machine need not reproduce a pose exactly (target 1's rank-1 pose came out 2.7 Å from the submitted one here), so the viewer labels these "re-docked" rather than presenting them as submitted.

### Keeping the data out of the repository

`data/`, `cache/` and `outputs/` are ignored by git and must stay that way: the images and
anything derived from them are third-party data (see [LICENCE.md](LICENCE.md)). The only
figures used in this repository's documents are the invented ones in
`submission_files/example_submission_files/example_spectra/`.
