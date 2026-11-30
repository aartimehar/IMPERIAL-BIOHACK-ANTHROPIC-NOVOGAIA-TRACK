"""Tests for PeakLift's API and server: PDF import, quality, reading, CORS.

Every figure here is drawn by the test itself (or is one of the invented
example figures), so no challenge data is needed and none is written.
"""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from biohack.extract.geometry import Panel
from biohack.extract.sticks import Stick
from biohack.web import api, documents, quality, server

EXAMPLE = Path("submission_files/example_submission_files/example_spectra/0001.png")

# ---------------------------------------------------------------- quality


def _plot(stick_columns: list[int], height: int = 200, width: int = 400) -> tuple[np.ndarray, Panel]:
    """A darkness map with a framed plot, an x-axis and sticks on it."""
    dark = np.zeros((height + 40, width), np.float32)
    baseline = height
    dark[baseline : baseline + 2, 10 : width - 10] = 1.0  # x-axis
    dark[10:baseline, 10:12] = 1.0  # y-axis (frame)
    dark[10:baseline, width - 12 : width - 10] = 1.0  # right frame
    for column in stick_columns:
        dark[baseline - 80 : baseline, column : column + 2] = 1.0
    return dark, Panel(10, baseline, baseline + 1, 12, width - 13, True)


def _stick(column: int) -> Stick:
    return Stick(x=column + 0.5, height=80, x_low=column, x_high=column + 1, top_row=120)


class TestQuality:
    def test_no_missed_sticks_when_every_one_was_read(self):
        dark, panel = _plot([100, 200, 300])
        assert quality.missed_sticks(dark, panel, [_stick(100), _stick(200), _stick(300)]) == []

    def test_a_dropped_stick_is_reported_where_it_stands(self):
        dark, panel = _plot([100, 200, 300])
        missed = quality.missed_sticks(dark, panel, [_stick(100), _stick(300)])
        assert len(missed) == 1
        assert missed[0]["x"] == pytest.approx(200.5)
        assert missed[0]["height"] == 80

    def test_frame_lines_are_not_peaks(self):
        dark, panel = _plot([])
        assert quality.missed_sticks(dark, panel, []) == []

    def test_no_calibration_scores_zero(self):
        dark, panel = _plot([100])
        result = quality.assess({"panels": [panel], "readings": [([_stick(100)], [], [])]}, dark)
        assert result["score"] == 0 and result["grade"] == "poor"

    def test_grades(self):
        assert quality.grade(95) == "good" and quality.grade(60) == "check" and quality.grade(10) == "poor"


# ---------------------------------------------------------------- PDF import


def _figure_pdf() -> bytes:
    """A page with two spectrum plots side by side and one below, plus text."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(8.27, 11.69))
    fig.text(0.1, 0.95, "Figure S3. MS/MS spectra of compounds 1-3 (invented)", fontsize=10)
    for x0, y0 in [(0.1, 0.6), (0.55, 0.6), (0.1, 0.15)]:
        ax = fig.add_axes([x0, y0, 0.35, 0.25])
        ax.vlines([91.05, 119.05, 147.04, 175.04], 0, [40, 100, 25, 70], color="k", lw=1)
        ax.set_xlim(50, 250)
        ax.set_ylim(0, 115)
        ax.set_xlabel("m/z")
    buffer = io.BytesIO()
    fig.savefig(buffer, format="pdf")
    plt.close(fig)
    return buffer.getvalue()


class TestDocuments:
    def test_finds_every_figure_on_a_page(self):
        figures, pages = documents.figures_from_pdf(_figure_pdf())
        assert pages == 1
        assert len(figures) == 3
        # Top row first, left to right, then the one below.
        lefts = [f.box[0] for f in figures]
        tops = [f.box[1] for f in figures]
        assert lefts[0] < lefts[1] and tops[2] > tops[0]

    def test_a_crop_is_readable_by_the_extractor(self):
        from biohack.extract.geometry import find_panels

        figure = documents.figures_from_pdf(_figure_pdf())[0][0]
        rgb = np.asarray(figure.image)
        assert len(find_panels(1.0 - rgb.min(axis=2).astype(np.float32) / 255.0)) == 1

    def test_not_a_pdf(self):
        assert not documents.is_pdf(b"\x89PNG\r\n\x1a\n")
        with pytest.raises(ValueError):
            documents.figures_from_pdf(b"%PDF-1.4 truncated")


# ---------------------------------------------------------------- API


class TestApi:
    def test_split_pdf_returns_named_pngs(self):
        result = api.split_pdf(_figure_pdf(), "../../My Report.pdf")
        assert result["pages"] == 1 and len(result["figures"]) == 3
        first = result["figures"][0]
        assert first["name"] == "MyReport-p1-fig1.png"
        assert first["png"].startswith("data:image/png;base64,")

    def test_names_are_rebuilt_not_trusted(self):
        assert api.clean_stem("../../etc/pass wd.png") == "passwd"
        assert api.clean_stem("---") == "figure"

    def test_content_decides_the_format(self):
        with pytest.raises(ValueError):
            api.read_figure(b"<svg onload=alert(1)>", "fig.png")
        with pytest.raises(ValueError):
            api.read_figure(b"", "fig.png")

    def test_formula_needs_peaks(self):
        assert "error" in api.formula({"metadata": {}, "peaks": []})

    @pytest.mark.skipif(not api.health()["ocr"], reason="Tesseract is not installed")
    def test_reads_an_example_figure(self):
        result = api.read_figure(EXAMPLE.read_bytes(), "upload.png")
        assert result["name"] == "upload.png"
        (spectrum,) = result["spectra"]
        assert spectrum["id"] == "upload"
        assert len(spectrum["peaks"]) == len(spectrum["printed"]) > 0
        assert any(spectrum["printed"])
        assert result["quality"]["grade"] in ("good", "check", "poor")
        assert "missed" not in result["quality"]

    def test_formula_from_a_printed_precursor(self):
        result = api.formula({
            "metadata": {"PEPMASS": "195.0877", "IONMODE": "positive"},
            "peaks": [[138.0662, 1.0], [110.0713, 0.3], [195.0877, 0.5]],
            "printed": [True, True, True],
        })
        assert result["formulas"][0]["formula"] == "C8H10N4O2"


# ---------------------------------------------------------------- server


@pytest.fixture
def running_server():
    server.configure("https://peaklift.example", rate_limit=3)
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    server.configure("", rate_limit=240)


def _request(url, data=None, headers=None, method=None):
    request = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as error:
        return error.code, dict(error.headers), error.read()


class TestServer:
    def test_health(self, running_server):
        status, headers, body = _request(f"{running_server}/api/health")
        assert status == 200 and "ocr" in json.loads(body)
        assert "Content-Security-Policy" in headers

    def test_cors_only_for_allowed_origins(self, running_server):
        _, allowed, _ = _request(f"{running_server}/api/health", headers={"Origin": "https://peaklift.example"})
        _, other, _ = _request(f"{running_server}/api/health", headers={"Origin": "https://evil.example"})
        assert allowed.get("Access-Control-Allow-Origin") == "https://peaklift.example"
        assert "Access-Control-Allow-Origin" not in other

    def test_preflight(self, running_server):
        status, headers, _ = _request(f"{running_server}/api/read", method="OPTIONS", headers={"Origin": "https://peaklift.example"})
        assert status == 204 and "POST" in headers["Access-Control-Allow-Methods"]

    def test_serves_the_site_and_never_outside_it(self, running_server):
        status, headers, body = _request(f"{running_server}/")
        assert status == 200 and b"PeakLift" in body
        _, _, body = _request(f"{running_server}/../../pyproject.toml")
        assert b"[project]" not in body

    def test_bad_upload_is_a_400(self, running_server):
        status, _, body = _request(f"{running_server}/api/read?name=x.png", data=b"not an image", method="POST")
        assert status == 400 and json.loads(body)["error"] == "not a PNG or JPEG image"

    def test_rate_limit(self, running_server):
        codes = [_request(f"{running_server}/api/read", data=b"x", method="POST")[0] for _ in range(5)]
        assert codes[:3] == [400, 400, 400] and codes[3:] == [429, 429]
