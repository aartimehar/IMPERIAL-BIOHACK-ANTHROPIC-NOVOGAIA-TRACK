"""Confidence tiers, fragment explanations and the database-free formula search.

None of these need `data/`: the structures and masses are textbook ones.
"""

import numpy as np

from biohack.identify import confidence, denovo
from biohack.identify.candidates import annotate_peaks, explain_peaks, ion_formula

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def test_tiers_follow_the_calibrated_rules():
    assert confidence.tier("library", 0.85, precursor_stated=True) == "high"
    assert confidence.tier("library", 0.85, precursor_stated=False) == "medium"
    assert confidence.tier("library", 0.75, precursor_stated=True) == "medium"
    assert confidence.tier("library", 0.75, precursor_stated=False) == "low"
    # The candidate route's score did not predict correctness, so it never rates above low.
    assert confidence.tier("candidate", 0.99) == "low"
    assert confidence.tier("library-analogue", 0.95) == "low"
    assert confidence.tier("none", 0.0) == "none"


def test_annotation_credits_exactly_what_the_score_credits():
    mz = np.array([121.03, 163.04, 181.05, 138.0, 77.0])
    intensity = np.array([1.0, 0.5, 0.2, 0.1, 0.3])
    result = annotate_peaks(ASPIRIN, mz, intensity, 181.05, True)
    score = explain_peaks(ASPIRIN, mz, intensity, 181.05, 0.0, True)
    assert abs(result["explained_fraction"] - score) < 1e-9
    assert result["peaks"][0]["ion"]  # the salicylic acid fragment has a formula


def test_ion_formula_adds_hydrogens_in_hill_order():
    assert ion_formula("C7H6O2", -1, True) == "C7H5O2+"
    assert ion_formula("C2H6O", -1, False) == "C2H5O-"
    assert ion_formula("", 1, True) == ""


def test_formula_search_puts_glucose_first():
    hits = denovo.formulas_for_mass(180.06339, 0.002)
    assert denovo.format_formula(hits[0][0]) == "C6H12O6"
    assert all(denovo.rdbe(counts) >= 0 for counts, _ in hits)


def test_printed_formula_is_ranked_from_mass_and_fragments():
    # Aspirin [M+H]+ and two of its fragments, at printed-label precision.
    query = denovo.DenovoQuery(
        precursor=181.0495,
        precursor_text="181.0495",
        stated=True,
        positive=True,
        adduct="[M+H]+",
        formula="C9H8O4",
        mz=np.array([121.0284, 163.0390, 181.0495]),
        intensity=np.array([1.0, 0.6, 0.2]),
        printed=np.array([True, True, True]),
    )
    result = denovo.analyse(query)
    assert result["printed_formula_rank"] == 1
    losses = {node.get("loss") for node in result["tree"]["nodes"]}
    assert "H2O" in losses  # 181 -> 163 is a loss of water
