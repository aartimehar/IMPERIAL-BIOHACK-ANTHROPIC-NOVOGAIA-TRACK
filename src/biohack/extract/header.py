"""Read acquisition details from the text printed on a plot.

Only what is printed is reported: a field that the figure does not show is
left out of the result, never guessed.
"""

from __future__ import annotations

import re

_NUMBER = r"(\d+(?:\.\d+)?)"
# Bounds that separate a misread oxygen from a genuine atom count. They are
# per element because the chemistry differs: a sugar can carry as much
# oxygen as carbon, while a molecule of this size holding twenty nitrogens
# does not occur. Each is a ceiling on what a small molecule plausibly has,
# not on what is possible in principle.
_MAX_CARBONS = 300
# element -> (share of the carbon count allowed, floor for small molecules)
_HETEROATOM_LIMITS = {
    # A nucleotide or a phosphorylated sugar carries more oxygen than
    # carbon (ATP is C10H16N5O13P3), and a perfluorinated chain more
    # fluorine, so these two need real headroom.
    "O": (2.0, 20),
    "F": (2.0, 16),
    "Cl": (2.0, 12),
    "Br": (2.0, 12),
    "I": (2.0, 12),
    # Nitrogen stays tight: it is what rules out reading "N203" as 203
    # nitrogens rather than as two nitrogens and three oxygens.
    "N": (0.5, 8),
}
_DEFAULT_HETEROATOM_LIMIT = (0.5, 8)
_ELEMENTS = {
    "C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Na", "K", "Si", "B", "Se",
}
# Monoisotopic masses, for checking a formula against the peaks beside it.
_MONOISOTOPIC = {
    "C": 12.0, "H": 1.007825, "N": 14.003074, "O": 15.994915, "P": 30.973762,
    "S": 31.972071, "F": 18.998403, "Cl": 34.968853, "Br": 78.918338,
    "I": 126.904473, "Na": 22.989770, "K": 38.963707, "Si": 27.976927,
    "B": 11.009305, "Se": 79.916522,
}
# How far above the neutral molecule a peak may still sit. The heaviest
# adduct worth allowing for is [M+K]+ at +39; 100 Da leaves room for that
# and for a stray mark read as a peak, while still being far below the
# gap between a real formula and a mangled one.
_ADDUCT_HEADROOM = 100.0
# Rings plus double bonds, as a share of the carbon count. Fused aromatics
# are the most unsaturated things here -- anthracene reaches 0.71 -- so
# anything past this is not a molecule but a formula read short, such as
# `C34H` left over from `C34H48O5`.
_MAX_UNSATURATION_RATIO = 0.75


def parse_header(texts: list[str], max_peak_mz: float | None = None) -> dict[str, str]:
    """Extract MGF header fields from the non-label text of one panel.

    `max_peak_mz` is the heaviest peak drawn in the panel, when it is known.
    It is used to throw out a formula that the molecule's own fragments
    contradict; see `parse_header`'s formula block below.
    """
    fields: dict[str, str] = {}
    joined = " ".join(texts)

    polarity = None
    precursor = None

    # "<file>.d: +MS2(533.3100), 40.0eV, 15.68min #1856"
    match = re.search(rf"([+-])\s*MS2?\s*\(\s*{_NUMBER}\s*\)", joined)
    if match:
        polarity, precursor = match.group(1), match.group(2)
    # "+ESI Product Ion (388.0937) CE 35"
    match = re.search(rf"([+-])\s*ESI.*?\(\s*{_NUMBER}\s*\)", joined)
    if match:
        polarity, precursor = match.group(1), match.group(2)
    # "MS2 919.3200 ES+ CE20"
    match = re.search(rf"MS2\s+{_NUMBER}", joined)
    if match and precursor is None:
        precursor = match.group(1)
    match = re.search(r"\bES([+-])", joined)
    if match and polarity is None:
        polarity = match.group(1)

    if precursor is not None:
        fields["PEPMASS"] = precursor
    if polarity is not None:
        fields["IONMODE"] = "positive" if polarity == "+" else "negative"
        fields["CHARGE"] = f"1{polarity}"

    match = re.search(rf"{_NUMBER}\s*eV\b", joined) or re.search(rf"\bCE\s*{_NUMBER}", joined)
    if match:
        fields["COLLISION_ENERGY"] = match.group(1)
    match = re.search(rf"{_NUMBER}\s*min\b", joined)
    if match:
        fields["RTINSECONDS"] = f"{float(match.group(1)) * 60:.1f}"
    match = re.search(r"#\s*(\d+)", joined)
    if match:
        fields["SCANS"] = match.group(1)

    for text in texts:
        repaired = repair_formula(text.strip())
        if repaired is None:
            continue
        # A fragment cannot outweigh the molecule it came from. A reading
        # lighter than the heaviest peak on the same plot is therefore not
        # that plot's compound but a token OCR cut short, so keep looking.
        if (
            max_peak_mz is not None
            and formula_mass(repaired) < max_peak_mz - _ADDUCT_HEADROOM
        ):
            continue
        fields["FORMULA"] = repaired
        break
    return fields


def formula_mass(formula: str) -> float:
    """Monoisotopic mass of an assembled formula, in daltons."""
    return sum(
        _MONOISOTOPIC[element] * count
        for element, count in _element_counts(formula).items()
    )


def is_formula(token: str) -> bool:
    """True for a molecular formula such as C21H24N2O5."""
    return repair_formula(token) is not None


def repair_formula(token: str) -> str | None:
    """Return the formula a token shows, correcting OCR, or None.

    OCR reads the letter O in a formula as a zero far more often than not:
    `C47H84O6` comes back as `C47H8406`, and on our own figures 283 of 373
    formulas were mangled this way. The digits are right, so the reading
    can be recovered rather than thrown away.

    Which zeros were really an O is decided by Hill notation, the
    convention every formula here is written in: carbon first, then
    hydrogen, then the other elements alphabetically. Readings also have to
    be chemically possible, which is what rules out the lazy alternative of
    reading every digit as a digit: `C10H1204` is Hill-ordered, but 1204
    hydrogens on ten carbons is not a molecule. Usually one reading
    survives both tests. Where more than one does, the token is ambiguous
    and nothing is reported.
    """
    token = token.strip()
    if not token or not token[0].isupper():
        return None
    readings = {
        formula: _element_counts(formula)
        for parsed in _readings(token)
        if (formula := _hill_formula(parsed)) is not None
    }
    if not readings:
        return None
    if len(readings) == 1:
        return next(iter(readings))

    # Two readings survive whenever the final count ends in a zero, because
    # `C20H40` is also `C20H4` plus an oxygen. Both are legal Hill notation
    # and both are possible molecules, so plausibility has to choose: the
    # phantom oxygen always steals hydrogens, leaving a formula far more
    # unsaturated than the one actually printed (C20H40 implies one ring or
    # double bond; C20H4O implies nineteen). Prefer the saturated reading.
    ranked = sorted(readings.items(), key=lambda item: _unsaturation(item[1]))
    best, runner_up = ranked[0], ranked[1]
    if _unsaturation(best[1]) == _unsaturation(runner_up[1]):
        return None  # genuinely indistinguishable
    return best[0]


def _readings(token: str) -> list[list[tuple[str, int]]]:
    """Every way to read a token as (element, count) pairs.

    A zero inside a digit run may be a digit or a misread O, so the run is
    split both ways and the alternatives are followed.
    """
    results: list[list[tuple[str, int]]] = []

    def walk(position: int, parsed: list[tuple[str, int]]) -> None:
        if len(results) > 64:  # a pathological token is not worth exploring
            return
        if position == len(token):
            if parsed:
                results.append(parsed)
            return

        element = _element_at(token, position)
        if element is None:
            return
        position += len(element)

        digits = ""
        while position + len(digits) < len(token) and token[position + len(digits)].isdigit():
            digits += token[position + len(digits)]

        # The count may stop before any zero in the run, with that zero
        # starting the next element instead.
        for taken in range(len(digits) + 1):
            if taken and digits[0] == "0":
                break  # a count never starts with zero
            if taken < len(digits) and digits[taken] != "0":
                continue  # only a zero can begin the next element
            count = int(digits[:taken]) if taken else 1
            walk(position + taken, parsed + [(element, count)])

    walk(0, [])
    return results


def _element_at(token: str, position: int) -> str | None:
    """The element symbol starting at `position`, reading a 0 as oxygen."""
    if token[position] == "0":
        return "0"  # stands for O; translated when the formula is assembled
    for length in (2, 1):
        symbol = token[position : position + length]
        if len(symbol) == length and symbol in _ELEMENTS:
            return symbol
    return None


def _is_possible(pairs: list[tuple[str, int]]) -> bool:
    """Reject atom counts no small molecule could have.

    These bounds only have to be loose enough to admit every real formula
    and tight enough to kill readings like 203 nitrogens. Where two
    readings both survive, `_unsaturation` decides between them.
    """
    counts = dict(pairs)
    carbons = counts.get("C", 0)
    if carbons > _MAX_CARBONS:
        return False
    # A saturated molecule has at most 2n+2 hydrogens on n carbons, plus
    # room for hydrogens on nitrogen and the like; 4n+4 is generous.
    if counts.get("H", 0) > 4 * carbons + 4:
        return False
    # Heteroatoms are outnumbered by carbon in anything organic, but not by
    # much: a nucleotide carries more oxygen than carbon, and a per-
    # fluorinated chain more fluorine. The floors keep small molecules such
    # as CHCl3 legal.
    for element, count in counts.items():
        if element in ("C", "H"):
            continue
        share, floor = _HETEROATOM_LIMITS.get(element, _DEFAULT_HETEROATOM_LIMIT)
        if count > max(share * carbons, floor):
            return False
    unsaturation = _unsaturation(counts)
    if unsaturation < 0:
        return False
    # Too unsaturated to be a molecule. This is what rules out the tails
    # OCR leaves when it loses the end of a token: `C20H2` implies twenty
    # rings and double bonds on twenty carbons, which nothing here is.
    return unsaturation <= _MAX_UNSATURATION_RATIO * carbons + 1


def _element_counts(formula: str) -> dict[str, int]:
    """Element counts of an assembled formula, as a dictionary."""
    return {
        element: int(count or 1)
        for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", formula)
        if element
    }


def _unsaturation(counts: dict[str, int]) -> float:
    """Rings plus double bonds implied by a formula.

    The standard measure of how unsaturated a molecule is. Negative means
    the formula cannot correspond to a molecule at all; a large value on
    few carbons means it could in principle but almost certainly does not.
    """
    halogens = sum(counts.get(element, 0) for element in ("F", "Cl", "Br", "I"))
    monovalent = counts.get("H", 0) + halogens
    trivalent = counts.get("N", 0) + counts.get("P", 0)
    return counts.get("C", 0) - monovalent / 2 + trivalent / 2 + 1


def _hill_formula(parsed: list[tuple[str, int]]) -> str | None:
    """Reassemble pairs into a formula, if they are valid Hill notation."""
    pairs = [("O" if element == "0" else element, count) for element, count in parsed]
    elements = [element for element, _ in pairs]
    if "C" not in elements or len(set(elements)) != len(elements):
        return None
    # A single element is not a formula worth reporting. Figures carry
    # tokens like "C18" (an LC column) that parse perfectly well as one,
    # and reporting a field the figure never showed costs us that field.
    if len(elements) < 2:
        return None
    if any(element not in _ELEMENTS for element in elements):
        return None
    if not _is_possible(pairs):
        return None
    # Hill order: carbon, then hydrogen, then everything else alphabetically.
    rest = elements[2:] if elements[:2] == ["C", "H"] else elements[1:]
    if elements[0] != "C" or rest != sorted(rest):
        return None
    return "".join(f"{element}{count if count > 1 else ''}" for element, count in pairs)
