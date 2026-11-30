// Tests for the browser's comparison and export code.
//   node --test tests/js/*.mjs
import { test } from "node:test";
import assert from "node:assert/strict";
import { compareSpectra, toMgf, toMsp, toCsv, toReport, csvCell, toFormat } from "../../src/biohack/web/static/js/spectra.js";

const A = [[100, 1], [150, 0.5], [200, 0.2]];

test("identical spectra score one", () => {
  const r = compareSpectra(A, A);
  assert.equal(r.score, 1);
  assert.equal(r.matched, 3);
  assert.deepEqual(r.onlyA, []);
});

test("disjoint spectra score zero", () => {
  assert.equal(compareSpectra(A, [[300, 1]]).score, 0);
});

test("tolerance decides what pairs", () => {
  const shifted = A.map(([mz, i]) => [mz + 0.05, i]);
  assert.equal(compareSpectra(A, shifted, 0.01).matched, 0);
  assert.equal(compareSpectra(A, shifted, 0.1).matched, 3);
});

test("each peak pairs at most once", () => {
  const r = compareSpectra([[100, 1]], [[99.98, 1], [100.02, 0.9]], 0.05);
  assert.equal(r.matched, 1);
  assert.deepEqual(r.onlyB, [1]);
});

test("peak order does not matter", () => {
  assert.equal(compareSpectra([...A].reverse(), A).score, 1);
});

test("tolerance must be positive", () => {
  assert.throws(() => compareSpectra(A, A, 0));
});

const RECORDS = [{
  id: "fig1", image: "fig1.png",
  metadata: { PEPMASS: "195.0877", IONMODE: "positive", ADDUCT: "[M+H]+", FORMULA: "C8H10N4O2" },
  peaks: [[138.0662, 1], [110.0713, 0.25]],
  quality: { score: 90, grade: "good", issues: [{ points: 10, reason: "No tick numbers were read." }] },
}];

test("MGF carries the header and peaks", () => {
  const text = toMgf(RECORDS);
  assert.ok(text.startsWith("BEGIN IONS\nTITLE=fig1\nPEPMASS=195.0877\nIONMODE=positive\nADDUCT=[M+H]+\n"));
  assert.ok(text.includes("138.0662 1.0000") && text.trimEnd().endsWith("END IONS"));
});

test("MSP scales intensities to 999", () => {
  const text = toMsp(RECORDS);
  assert.ok(text.includes("PrecursorMZ: 195.0877") && text.includes("Precursor_type: [M+H]+"));
  assert.ok(text.includes("Num Peaks: 2") && text.includes("138.0662 999") && text.includes("110.0713 250"));
});

test("CSV has one row per peak; report one per spectrum", () => {
  assert.equal(toCsv(RECORDS).trim().split("\n").length, 3);
  const report = toReport(RECORDS).trim().split("\n");
  assert.ok(report[1].startsWith("fig1,fig1.png,90,good,2,195.0877,[M+H]+,C8H10N4O2,"));
});

test("OCR text cannot break a file or a spreadsheet", () => {
  const bad = [{ ...RECORDS[0], id: "=cmd", metadata: { INSTRUMENT: "Orbitrap\nEND IONS" } }];
  assert.ok(toMgf(bad).includes("INSTRUMENT=Orbitrap END IONS"));
  assert.ok(toCsv(bad).includes("'=cmd"));
  assert.equal(csvCell('a,"b"'), '"a,""b"""');
});

test("unknown export format is refused", () => {
  assert.throws(() => toFormat("xlsx", RECORDS));
});
