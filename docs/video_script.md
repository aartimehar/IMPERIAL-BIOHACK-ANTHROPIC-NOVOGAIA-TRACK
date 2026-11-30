# Two-minute video: script and shot list

For whoever records and edits the submission video. The brief asks for how we tackled
images, molecules and binders, and what we would do with no spectral or molecular
database. Total is 120 seconds and 295 spoken words, just under 2.5 words a second.

Numbers in the "What is said" column are written as they are spoken. Every one was
re-measured from this repository on 28 November or is traced to a document below; the
[claims section](#claims-to-keep-honest) says what each one does and does not support.

## Shot list

| # | Time | Seconds | What is on screen | What is said |
| --- | --- | ---: | --- | --- |
| 1 | 0:00–0:10 | 10 | The six example figures tiled, then one filling the frame. Caption: "1,545 images. No data." | A collaborator sent us fifteen hundred pictures of mass spectra instead of data. We read them back into spectra, named the molecules, and looked for binders. |
| 2 | 0:10–0:26 | 16 | Terminal, live: `biohack-extract` on example figure `0004.png`. Split screen: the three-panel figure on the left, the three MGF blocks `0004a`–`0004c` appearing on the right. | We built our own extractor. It finds the axes, splits stacked panels, measures every stick, and reads the printed labels with OCR on text we segment ourselves. Nothing is looked up at run time. Two thousand spectra came out. |
| 3 | 0:26–0:47 | 21 | Terminal: `biohack-audit` printing its table, the "strong" row highlighted. Cut to the first table of `docs/validation.md`, the "Found, distinct" column highlighted. | Where a mass is printed, our median error is one ten-thousandth of a dalton. Unlabelled peaks come from pixels, to about six hundredths, and we measured that as resolution, not calibration. On four hundred synthetic figures we drew ourselves, we recover eighty-three percent of distinct peaks. Small and stacked figures are weakest. |
| 4 | 0:47–1:01 | 14 | Terminal: the end of a `biohack-identify` run, with the line `1990/2000 named` and the library / candidate split. | Each spectrum is searched against the reference library. If nothing matches convincingly, we fragment the fifteen hundred candidate structures in silico and keep the one that best explains the peaks. That names all but ten. |
| 5 | 1:01–1:21 | 20 | Terminal: `biohack-identify --evaluate` output. Caption for the formula result: "candidate-only top-1: 27% → 51% with the true formula". | Named is not correct. On held-out library spectra, degraded like our images, top-one accuracy is sixty-eight percent with a header and fifty-four without. Knowing the formula lifts candidate-only matches from twenty-seven to fifty-one percent, but our OCR misreads most printed formulas, so we bank little of that yet. |
| 6 | 1:21–1:36 | 15 | Terminal: `biohack-bind redock` finishing, then the docked pose in the pocket if a viewer is to hand. | For binders we re-implemented the Vina scoring function in NumPy, so it installs anywhere. We dock each molecule into the five pockets and assign one per protein. Redocking a crystal cofactor lands within a fifth of an ångström. |
| 7 | 1:36–1:56 | 20 | Four boxes appearing in turn: formula → fragment tree → candidate structures → dock into the pocket. One line of text each, no more. | With no library and no database, we would fix the formula from exact mass and isotopes, build a fragmentation tree from the mass differences, enumerate structures that fit, and dock the shortlist into the known pocket. The honest output is a ranked shortlist for a chemist, not one structure. |
| 8 | 1:56–2:00 | 4 | The README's "Reproduce" block. | It all runs offline, from one lock file. |

Shots 2 to 6 are the pipeline running, which is 86 of the 120 seconds. Shot 7 is the only
slide.

## Claims to keep honest

Each line is a claim in the script, what backs it, and where it stops.

**"Median error is one ten-thousandth of a dalton" (shot 3).** From `uv run biohack-audit`:
2,214 strong peaks, median error 0.0001 Da. Say "median", not "accurate to". The 95th
percentile for the same peaks is 0.08 Da, and the audit only covers the 542 spectra that
matched the library confidently, which are the ones that extracted well. The synthetic
harness gives the other side: 71% of labelled peaks are read to within 0.01 Da, so about
three in ten labels are misread or missed.

**"We measured that as resolution, not calibration" (shot 3).** In
[extraction_accuracy.md](extraction_accuracy.md), scatter is larger than offset in 439 of
449 spectra, and the scatter is about a quarter of a pixel. That is a measurement, not a
proof: the script says "measured", and should not say "proved".

**"Eighty-three percent of distinct peaks" (shot 3).** From [validation.md](validation.md):
400 synthetic figures, 10,228 drawn peaks. It is an estimate on figures we rendered to
imitate the real ones, not a score on the challenge images. Counting every drawn peak,
including those hidden inside a taller neighbour's stick, the figure is 72%, and 12% of
the peaks we report are spurious. If there is room for only one number, 83% is the fair
one to say, but do not drop "synthetic".

**"Two thousand spectra" (shot 2).** `submission_files/spectra.mgf` has 2,000 blocks from
1,545 images. One of them is empty.

**"That names all but ten" (shot 4).** `structures.csv` has 1,990 rows
with a structure. A name is a guess, which the rules reward, and shot 5 says so in its
first sentence. Do not let an edit cut that sentence.

**"Sixty-eight percent with a header and fifty-four without" (shot 5).** From
`uv run biohack-identify --evaluate`: 278 held-out library spectra, 67.6% and 54.0%. Only
609 of our 2,000 spectra have a precursor mass read from a header, so most of the
submission is in the 54% case. These are library spectra with noise added, not real
extractions, so the true figure on the challenge images is probably lower.

**"From twenty-seven to fifty-one percent" (shot 5).** This is the claim that most
overstates what we submitted, and the script is worded to say so.

- The measurement is real: 140 spectra with the compound removed from the library, 27.1%
  top-1 without a formula and 50.7% with one (`evaluate_candidate_path`).
- The test is given the library's true formula. The submission gets the formula by OCR.
- In `spectra.mgf`, 373 spectra have a formula, and 286 of those were read with no oxygen
  at all, because the OCR reads the letter O as a zero (`C8H8O3` becomes `C8H803`). Only
  74 of the 368 named answers agree with the formula as it was read.
- A misread formula mostly does no harm, because both searches ignore a formula that
  matches nothing. It also does no good, so the lift is mostly unrealised.

If the formula reading is fixed before recording, re-run the identification and replace
the last sentence of shot 5 with the result. If it is not, keep the sentence as written.

**"Redocking a crystal cofactor lands within a fifth of an ångström" (shot 6).** This
comes from `docs/docking_design.md` on the `bind` branch and has not been re-run for this
script. It is the easy case: the search starts from the crystal's own conformer. Starting
from a SMILES, as a real run does, the same notes record a pose 7 Å out before the
flexible stage was added, and give no final figure.

**Shot 6 has nothing to show yet.** When this script was written the docking code was on
the unmerged `bind` branch, `submission_files/targets.csv` held only its header, and there
were no pose files. Before recording, either merge and run it, and add one sentence of
result, or cut the redocking sentence and end the shot on "one per protein". Do
not show a ranking that was not produced by the committed code.

**"Nothing is looked up at run time" (shot 2).** No module under `src/` imports a network
library. Tesseract runs locally.

**The proposal (shot 7)** is a plan, and the script presents it as one. Nothing in it is
implemented beyond the candidate fallback and the docking.

## Recording notes

**Use only the invented example figures on screen.** The challenge images and anything
read from them are third-party data that we may not republish, and a video is a
publication. Every figure in the video should come from
`submission_files/example_submission_files/example_spectra/`. For the same reason, do not
scroll through `submission_files/spectra.mgf` or `structures.csv`: show the summary line a
command prints, not the rows.

Commands for the terminal shots, run from the repository root:

```bash
# Shot 2: a three-panel example figure, about ten seconds
uv run biohack-extract submission_files/example_submission_files/example_spectra/0004.png --output outputs/demo.mgf

# Shot 3: about a minute; show the last ten lines
uv run biohack-audit

# Shot 4: several minutes; record the end of the run
uv run biohack-identify --output outputs/structures_demo.csv

# Shot 5: several minutes; record the printed accuracy lines
uv run biohack-identify --evaluate

# Shot 6: needs the bind branch
uv run biohack-bind redock
```

Speed up the long runs in the edit and show a "sped up" label, so that nobody takes a
four-minute run for a four-second one.

The narration is 295 words, which leaves no slack. If a take runs long, cut in this order: the last sentence of
shot 3, then shot 8.
