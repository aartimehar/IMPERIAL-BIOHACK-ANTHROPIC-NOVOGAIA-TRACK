# Image survey and extractor design

What the spectrum images look like, what makes them hard to read, and the
extractor design that follows. Based on a manual look at 19 of the 1,545
images, chosen to cover both file formats, the size extremes and the tall
(stacked) images. The variants are reliable; their proportions are not measured.

No real spectrum values appear in this file. Example figures should come from
`submission_files/example_submission_files/example_spectra/` only.

## What the images look like

**Formats and sizes.** 1,364 PNG and 181 JPEG. Widths run from about 630 to
about 6,150 px, so nothing can be hard-coded in pixels. Roughly 100 images are
taller than they are wide; those are the stacked ones.

**Three plot styles.**

| Style | Frame | Y axis | Other marks |
| --- | --- | --- | --- |
| Relative | open (left and bottom axes only) | "Relative intensity (%)" or "Relative Abundance", ticks at 0, 50, 100 | x label "m/z" |
| Intens. | full box | "Intens." and "x10^n" top-left, no ticks | header line top-right; "m/z" bottom-right |
| Counts | full box | "x10^n" and a number top-left, no ticks | x label "Counts vs. Mass-to-Charge (m/z)"; labels often rotated 90° |

**Stacked panels.** Four or five panels lettered a, b, c… in bold, sharing one
x-axis. Only the bottom panel has tick numbers. Each panel is its own spectrum
(`0578a`, `0578b`, …).

**Sticks.** Black, navy, blue or green, 1–3 px wide. Fonts vary between serif
and sans-serif.

## What makes extraction hard

- **Peak labels carry the precision.** Labels print m/z to 3–5 decimals. One
  pixel is worth anywhere from 0.01 to 0.6 Da depending on the axis range, so
  pixel position alone cannot give accurate m/z; the labels can.
- **Labels are not always above their peak.** Crowded labels are stacked and
  joined to their stick by a thin grey leader line. The extractor has to follow
  those lines and must not count them as peaks.
- **Peaks merge.** Several labels can point at what is a single stick on
  screen, when peaks sit closer together than one pixel.
- **Some labelled peaks are nearly invisible**: a label with almost no stick.
- **Headers are partial.** When present, the header line has the form
  `<file>.d: <+|->MS2(<precursor>), <CE>eV, <RT>min #<scan>`, with the collision
  energy sometimes missing. An adduct can appear inside a peak label, after the
  m/z. Many images have no header at all.
- **Top-left text is mixed.** Sometimes a molecular formula (useful for
  identification), sometimes a sample name such as a fraction or compound
  number (not an MGF field).
- **Intensity is relative.** Two of the three styles have no y scale, so
  intensities are written as a fraction of the tallest peak, as in the example
  MGF.

## Extractor design

1. **Find the axes** from their long dark lines, and split stacked images into
   panels on the repeated baselines.
2. **Calibrate x.** Read the tick numbers and fit a line from pixel column to
   m/z. For stacked images, reuse the bottom panel's fit for every panel.
3. **Detect sticks** by colour and vertical run up from the baseline, ignoring
   grey leader lines. Height over the tallest stick gives relative intensity.
4. **Read the peak labels**, attach each to its stick (directly above, or via
   its leader line), and use the label's value as that peak's m/z. Unlabelled
   sticks keep their pixel-derived m/z.
5. **Parse the header** and the top-left text with fixed patterns, and write
   only the fields that are printed.

Text is read with a local OCR engine. Nothing in the pipeline uses the network.

## Validation

There is no ground truth for the challenge images. The check is to render
library spectra in a similar style, run them through the extractor, and
measure m/z and intensity error against the known peaks.
