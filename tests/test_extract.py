"""Tests for reading a figure: axis detection and header text.

The figures here are drawn by hand rather than taken from the challenge set,
so the expected answer is known and no data is needed to run them.

The formula line has been the most error-prone thing on the plots: OCR reads
its letter O as a zero, and it drops characters off the end. Both failures
produce something that still looks like a formula, so they are caught here
rather than in the output.
"""

from __future__ import annotations

import numpy as np
import pytest

from biohack.extract.geometry import find_panels
from biohack.extract.header import formula_mass, parse_header, repair_formula


class TestRepairFormula:
    """OCR reads the letter O in a formula as a zero; the reader puts it back."""

    def test_restores_an_oxygen_read_as_a_zero(self):
        assert repair_formula("C8H803") == "C8H8O3"
        assert repair_formula("C47H8406") == "C47H84O6"
        assert repair_formula("C19H25N504") == "C19H25N5O4"
        assert repair_formula("C20H16010") == "C20H16O10"

    def test_leaves_a_formula_that_is_already_right(self):
        for formula in ("C40H77NO9", "C43H80NO7P", "C6H6"):
            assert repair_formula(formula) == formula

    def test_rejects_a_formula_too_unsaturated_for_its_carbon_count(self):
        """`CO2` is a real molecule but not a reading worth keeping.

        Two degrees of unsaturation on one carbon puts it past the ceiling
        that throws out the tails OCR leaves when it loses the end of a
        token, and none of these figures annotates a peak as carbon
        dioxide. Losing it is the price of rejecting `CO` and `C4O`.
        """
        assert repair_formula("CO2") is None

    def test_rejects_text_that_is_not_a_formula(self):
        for text in ("S4", "F24-4", "Peak 23", "Cpd. 21", "409.1715", "100", ""):
            assert repair_formula(text) is None

    def test_rejects_a_token_ocr_mangled_beyond_recovery(self):
        # "C25H27ClN4O2" with three characters misread: no reading survives.
        assert repair_formula("C2SH27CIN402") is None

    def test_a_panel_s_text_yields_the_repaired_formula(self):
        assert parse_header(["S4", "C20H16010"])["FORMULA"] == "C20H16O10"


def _crowded_figure() -> np.ndarray:
    """A plot whose sticks are packed tightly enough to touch each other.

    Below a certain spacing the sticks merge near the axis into rows of
    unbroken ink that are long enough to pass for part of the axis line, but
    stop short of its ends. Reading the axis from those rows puts its ends in
    the wrong place, which is what this figure is for.
    """
    darkness = np.zeros((300, 400), dtype=np.float32)
    axis_left, axis_right, baseline = 20, 380, 200
    darkness[baseline : baseline + 2, axis_left : axis_right + 1] = 1.0  # x-axis
    darkness[40 : baseline + 2, axis_left : axis_left + 2] = 1.0  # y-axis
    for tick in range(axis_left, axis_right + 1, 60):
        darkness[baseline + 2 : baseline + 7, tick : tick + 2] = 1.0
    rng = np.random.default_rng(0)
    for column in range(80, 301, 3):  # sticks, every third column
        height = int(rng.integers(5, 150))
        darkness[baseline - height : baseline, column : column + 2] = 1.0
    darkness[baseline - 4 : baseline, 80:302] = 1.0  # where they touch
    return darkness


class TestFindPanels:
    def test_touching_sticks_do_not_become_part_of_the_axis(self):
        panels = find_panels(_crowded_figure())
        assert len(panels) == 1
        panel = panels[0]
        # The axis line is two rows, not the six that the sticks make with it.
        assert panel.baseline_top == 200
        assert panel.baseline_bottom == 201
        # Its ends are the axis's, not the narrower span of the sticks.
        assert panel.left < 50
        assert panel.right > 301

    def test_a_plain_figure_is_still_read(self):
        darkness = np.zeros((300, 400), dtype=np.float32)
        darkness[200:202, 20:381] = 1.0
        for tick in range(20, 381, 60):
            darkness[202:207, tick : tick + 2] = 1.0
        for column, height in ((100, 80), (200, 150), (300, 40)):
            darkness[200 - height : 200, column : column + 2] = 1.0
        panels = find_panels(darkness)
        assert len(panels) == 1
        assert panels[0].baseline_top == 200


@pytest.mark.parametrize(
    "token, expected",
    [
        ("C40H78NO8P", "C40H78NO8P"),
        ("C15H10O7", "C15H10O7"),
        ("C20H16O10", "C20H16O10"),
        # Zeros OCR read in place of the letter O are put back.
        ("C47H8406", "C47H84O6"),
        ("C21H3005", "C21H30O5"),
    ],
)
def test_formula_is_read_or_repaired(token: str, expected: str) -> None:
    assert repair_formula(token) == expected


@pytest.mark.parametrize(
    "token",
    [
        "C18",  # an LC column, printed in the method line
        "S4",  # a sample label
        "Fraction",  # a word
        "",
        # Tails left when OCR loses the end of a token. Each is legal Hill
        # notation but far too unsaturated to be a molecule.
        "C34H",
        "C20H2",
        "C4O",
        "CO",
    ],
)
def test_non_formulas_are_rejected(token: str) -> None:
    assert repair_formula(token) is None


def test_fused_aromatics_are_still_accepted() -> None:
    """The unsaturation ceiling must not reject real, very unsaturated rings."""
    assert repair_formula("C24H12") == "C24H12"  # coronene
    assert repair_formula("C14H10") == "C14H10"  # anthracene


def test_formula_mass_is_monoisotopic() -> None:
    assert formula_mass("C40H78NO8P") == pytest.approx(731.547, abs=0.01)
    assert formula_mass("C8H10N4O2") == pytest.approx(194.080, abs=0.01)


def test_formula_lighter_than_its_own_fragments_is_dropped() -> None:
    """A fragment cannot outweigh the molecule, so such a reading is wrong."""
    assert parse_header(["C15H10O7"], max_peak_mz=998.8) == {}
    # Without the peaks there is nothing to contradict it.
    assert parse_header(["C15H10O7"])["FORMULA"] == "C15H10O7"


def test_a_good_formula_later_in_the_text_still_wins() -> None:
    """Rejecting one token must not stop the search at that token."""
    fields = parse_header(["Fraction 7", "C18", "C40H78NO8P"], max_peak_mz=730.6)
    assert fields["FORMULA"] == "C40H78NO8P"


def test_an_adduct_peak_above_the_neutral_mass_is_tolerated() -> None:
    """[M+K]+ sits 39 Da above the molecule; that must not drop the formula."""
    fields = parse_header(["C8H10N4O2"], max_peak_mz=formula_mass("C8H10N4O2") + 39)
    assert fields["FORMULA"] == "C8H10N4O2"


def test_printed_fields_are_read_and_absent_ones_left_out() -> None:
    fields = parse_header(["S4", "MS2 439.0640 ES+"])
    assert fields["PEPMASS"] == "439.0640"
    assert fields["IONMODE"] == "positive"
    assert fields["CHARGE"] == "1+"
    assert "COLLISION_ENERGY" not in fields
