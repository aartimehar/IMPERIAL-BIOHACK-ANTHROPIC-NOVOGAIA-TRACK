# A worked example

What a filled-in submission looks like. **Everything here is invented** — made-up spectra of common compounds, arbitrary protein guesses. None of it is an answer to the real challenge.

6 images in `example_spectra/`, 8 spectra, because `0004.png` is a 3-panel figure.

| Image | Spectrum IDs |
| --- | --- |
| `0001.png` | `0001` |
| `0002.png` | `0002` |
| `0003.png` | `0003` |
| **`0004.png`** | **`0004a`, `0004b`, `0004c`** |
| `0005.png` | `0005` |
| `0006.png` | `0006` |

## What to notice in the files

**`spectra.mgf`** — one block per spectrum, `TITLE=` the spectrum ID. The example carries fewer peaks than the images actually contain and rounds some masses, because that is what reading a picture gives you. Do not feel you have to produce something perfect.

Metadata appears only where the image showed it. `0003` has no `COLLISION_ENERGY` line because that figure prints no collision energy. **The header fields are scored**, inside the 35% for reading the images, and only on the fields the picture printed — so a missing `COLLISION_ENERGY` there costs nothing, and inventing one would not help.

**`structures.csv`** — `0006` has both columns blank, because we could not identify it. That is what a "no call" looks like. 

**`targets.csv`** — up to three ranked guesses per protein, and no more: a fourth row zeroes that target. Target 3 uses all three; target 4 commits to one. Rank 1 is worth double a rank 2 or 3, and a wrong guess costs nothing, so there is no reason to leave a second or third guess unused when you are unsure.


