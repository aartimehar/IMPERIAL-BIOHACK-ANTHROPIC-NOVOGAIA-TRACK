"""Read MGF files: the reference library and the extractor's own output."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class MgfSpectrum:
    """One BEGIN IONS ... END IONS block."""

    title: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    peaks: list[tuple[float, float]] = field(default_factory=list)  # (m/z, intensity)


def parse_blocks(lines) -> list[MgfSpectrum]:
    """Parse every complete block found in an iterable of text lines."""
    spectra: list[MgfSpectrum] = []
    current: MgfSpectrum | None = None
    for raw in lines:
        line = raw.strip()
        if line == "BEGIN IONS":
            current = MgfSpectrum()
        elif current is None or not line or line.startswith("#"):
            continue
        elif line == "END IONS":
            spectra.append(current)
            current = None
        elif line[0].isdigit():
            mz, intensity = line.split()[:2]
            current.peaks.append((float(mz), float(intensity)))
        elif "=" in line:
            key, value = line.split("=", 1)
            if key == "TITLE":
                current.title = value
            else:
                current.metadata[key] = value
    return spectra


def read_mgf(path: str | Path) -> list[MgfSpectrum]:
    """Read a whole (small) MGF file."""
    with open(path, encoding="utf-8") as handle:
        return parse_blocks(handle)


def sample_library(
    path: str | Path, count: int, seed: int, min_peaks: int = 3, max_peaks: int = 40
) -> list[MgfSpectrum]:
    """Draw `count` spectra from a large library without reading all of it.

    The library is several hundred megabytes, so instead of parsing it the
    sampler jumps to seeded random byte offsets and takes the first complete
    block after each. The same seed always gives the same spectra. (Long
    records are a little more likely to be hit; that does not matter here.)
    """
    path = Path(path)
    size = path.stat().st_size
    rng = np.random.default_rng(seed)
    chosen: dict[str, MgfSpectrum] = {}
    with open(path, "rb") as handle:
        for _ in range(50 * count):
            if len(chosen) == count:
                break
            handle.seek(int(rng.integers(0, size)))
            block: list[str] = []
            started = False
            for raw in handle:
                line = raw.decode("utf-8", errors="replace").strip()
                started = started or line == "BEGIN IONS"
                if started:
                    block.append(line)
                    if line == "END IONS":
                        break
            parsed = parse_blocks(block)
            if not parsed:
                continue
            spectrum = parsed[0]
            if min_peaks <= len(spectrum.peaks) <= max_peaks and max(i for _, i in spectrum.peaks) > 0:
                chosen.setdefault(spectrum.title, spectrum)
    if len(chosen) < count:
        raise ValueError(f"could only sample {len(chosen)} of {count} spectra from {path}")
    return list(chosen.values())
