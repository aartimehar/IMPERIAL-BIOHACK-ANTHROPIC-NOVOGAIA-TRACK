# PeakLift

**Turn mass-spectrum figures into data. Free, no sign-up, files never stored.**

Mass spectra get shared as pictures: in papers, supplier certificates, contract-lab reports and screenshots from vendor software. PeakLift reads those pictures back into peak lists, checks every reading against the figure it came from, and exports to the formats spectrometry tools use.

- **Images and whole PDFs.** Every spectrum plot in a document is found and read, including stacked panels.
- **Printed precision kept.** Tick numbers calibrate the m/z axis. Printed peak labels keep their decimals, and precursor, adduct, formula and ion mode are read from the figure.
- **A quality check on every figure.** Peaks drawn but not read, a poor axis fit and unreadable numbers are each flagged in words. The spectrum is redrawn on the figure's own axes so you can compare the two by eye.
- **Compare.** Matched-peak cosine between any two spectra, with a mirror plot and a 3D view. The tolerance is a slider, and one button finds the closest match in your workspace.
- **Formula from the masses.** Molecular formulas that fit the precursor, ranked by how much fragment intensity they explain. No database needed.
- **Export.** MGF (GNPS, MZmine, matchms), MSP (NIST MS Search, MS-DIAL), CSV, and a quality report.

## How it's built

```
Browser (static site on Vercel)              API (container with Tesseract)
  src/biohack/web/static/                      src/biohack/web/server.py
  - landing page, workspace, compare           - POST /api/read     figure -> spectra + quality
  - workspace kept in IndexedDB          ───►  - POST /api/pdf      PDF -> its spectrum figures
  - comparison and export run in the page      - POST /api/formula  spectrum -> formulas
  - demo pre-read, so it works without the API - GET  /api/health
```

- **The API is stateless.** Every request carries what it needs and gets the whole answer back. Nothing is written to disk beyond a temporary file deleted before the reply, and there are no sessions or cookies. Your workspace lives in your browser.
- **No paid services.** Reading uses the code in this repository and Tesseract (open-source OCR). No AI or other paid API is called, so a visitor's upload costs nothing beyond hosting.
- **Why two parts:** Vercel serves static sites and short functions, but can't install Tesseract. The API therefore runs in a small container, for example on Render's free tier, and the website calls it.

The extraction pipeline itself is under `src/biohack/extract/`, and the formula search is `src/biohack/identify/denovo.py`.

## Run it locally

You need [uv](https://docs.astral.sh/uv/) and [Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html). On Windows the installer's default location is found automatically; elsewhere put it on `PATH` or set `TESSERACT_CMD`.

```bash
uv sync
uv run peaklift --open          # http://127.0.0.1:8000: website and API together
```

Open `http://127.0.0.1:8000/#/demo` to go straight to the demo.

## Deploy

### 1. The API: Render (free)

[render.yaml](render.yaml) is a Render Blueprint for the API.

1. Sign up at https://render.com with GitHub.
2. Open https://dashboard.render.com/blueprint/new, pick this repository, and click **Apply**. Render builds the [Dockerfile](Dockerfile) on the free plan.
3. When it's live, check `https://<service>.onrender.com/api/health` returns `"ok": true`.
4. If your website isn't at `https://peaklift-project.vercel.app`, change `PEAKLIFT_ALLOWED_ORIGINS` in the service's **Environment** settings.

The reader needs about 110 MB of memory, so the free 512 MB instance is enough. Free services sleep after about 15 minutes idle and take up to a minute to wake. The site shows "Reader waking up…" while that happens, and the demo never needs the API.

The Dockerfile also runs on Google Cloud Run, Fly.io, Railway or Koyeb. Hugging Face Spaces works too, but Docker Spaces now need a PRO subscription.

| API setting (environment) | Default | |
| --- | --- | --- |
| `PEAKLIFT_ALLOWED_ORIGINS` | none (same origin only) | Comma-separated sites allowed to call the API |
| `PEAKLIFT_RATE_LIMIT` | 240 | Requests per visitor address per 10 minutes |
| `HOST`, `PORT` | 127.0.0.1, 8000 | Set by the Dockerfile to 0.0.0.0, 7860 |

### 2. The website: Vercel

1. Edit [src/biohack/web/static/config.js](src/biohack/web/static/config.js) and set `apiBase` to your API's address.
2. Import the repository in Vercel (or run `vercel deploy`). [vercel.json](vercel.json) serves `src/biohack/web/static/` as a static site with security headers, with no build step. [.vercelignore](.vercelignore) uploads only that folder.

Vercel's free Hobby plan is for non-commercial use. Move to Pro before you charge for anything or run it as a business.

### Rebuilding the demo

The demo is six **invented** example figures, read in advance:

```bash
uv run python scripts/build_demo.py   # writes src/biohack/web/static/demo/
```

## Tests

```bash
uv run pytest                         # pipeline, API and server
node --test tests/js/*.mjs            # comparison and export code that runs in the browser
```

## Data and licences

Nothing under `data/`, `cache/` or `outputs/` is ever committed, deployed or built into an image (see [CLAUDE.md](CLAUDE.md)). Those folders can hold third-party spectra from the project's origins, and those spectra may not be republished. The only figures this repository publishes are the invented examples. See [LICENCE.md](LICENCE.md).

PDF rendering uses pdfium through `pypdfium2` (Apache-2.0 / BSD-3-Clause), chosen over PyMuPDF because PyMuPDF's AGPL licence would bind a commercial product.

## Credits

PeakLift grew out of a team entry to Imperial BioHack 2026 × Anthropic (Novogaia track). The original extraction, identification and docking pipeline was largely written by **Anant Jain**, with contributions from **Arnav Gupta**, **Starlink-FTC** and **Aarti Meharchandani**. The hackathon brief and how the original submission was reproduced are kept in [docs/hackathon.md](docs/hackathon.md).

Maintained by Aarti Meharchandani.
