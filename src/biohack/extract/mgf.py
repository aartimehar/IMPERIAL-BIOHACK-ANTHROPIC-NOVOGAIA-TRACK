"""Write extracted spectra in the submission's MGF format."""

from __future__ import annotations

from pathlib import Path

from biohack.extract.pipeline import Spectrum

# Header lines are written in this order; anything else follows alphabetically.
_FIELD_ORDER = ["PEPMASS", "CHARGE", "IONMODE", "ADDUCT", "COLLISION_ENERGY", "INSTRUMENT"]


def format_spectrum(spectrum: Spectrum) -> str:
    """Return one BEGIN IONS ... END IONS block."""
    lines = ["BEGIN IONS", f"TITLE={spectrum.spectrum_id}"]
    ordered = [key for key in _FIELD_ORDER if key in spectrum.metadata]
    ordered += sorted(key for key in spectrum.metadata if key not in _FIELD_ORDER)
    lines += [f"{key}={spectrum.metadata[key]}" for key in ordered]
    lines += [f"{mz:.4f} {intensity:.4f}" for mz, intensity in spectrum.peaks]
    lines.append("END IONS")
    return "\n".join(lines)


def write_mgf(spectra: list[Spectrum], path: str | Path) -> None:
    """Write all spectra to one MGF file, blocks separated by a blank line."""
    Path(path).write_text("\n\n".join(format_spectrum(s) for s in spectra) + "\n")
