"""Turn the OCR text of a peak label into an m/z value.

OCR of a label is unreliable in one specific way: a stick or leader line
often runs through the label, and comes out as "/", "|", "," or "!" where
the decimal point should be, or swallows the point entirely. The digits
themselves usually survive.

So the decimal point is not trusted. The digits are kept, and the point is
put back wherever makes the value agree with the label's position on the
x-axis, which is known to within a few pixels.
"""

from __future__ import annotations

import re

# Characters OCR commonly produces in place of a digit.
_DIGIT_LOOKALIKES = str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1", "S": "5", "B": "8"})
_ADDUCT = re.compile(r"\[\s*\d*M[^\]]*\]\s*\d*[+-]")


def split_adduct(text: str) -> tuple[str, str | None]:
    """Split "762.7025 [M+NH4]+" into the number text and the adduct."""
    match = _ADDUCT.search(text)
    if not match:
        return text, None
    adduct = re.sub(r"\s+", "", match.group(0))
    return text[: match.start()] + text[match.end() :], adduct


def looks_numeric(text: str) -> bool:
    """True when the text is plausibly a number that OCR may have mangled."""
    digits = sum(character.isdigit() for character in text)
    letters = sum(character.isalpha() for character in text)
    return digits >= 3 and letters <= 1


def parse_label(text: str, expected_mz: float, tolerance: float) -> float | None:
    """Return the m/z a label shows, or None if it is not a peak label.

    `expected_mz` is the m/z at the label's position on the axis, and
    `tolerance` how far the label may sit from its peak, both in m/z units.
    """
    if not looks_numeric(text):
        return None
    digits = re.sub(r"\D", "", text.translate(_DIGIT_LOOKALIKES))
    if len(digits) < 4:
        return None

    best = None
    # Try the decimal point after 1, 2, 3 and 4 digits; keep the best fit.
    for whole_digits in range(1, min(4, len(digits) - 2) + 1):
        value = float(f"{digits[:whole_digits]}.{digits[whole_digits:]}")
        error = abs(value - expected_mz)
        if error <= tolerance and (best is None or error < best[0]):
            best = (error, value, len(digits) - whole_digits)
    if best is None:
        return None
    return round(best[1], best[2])
