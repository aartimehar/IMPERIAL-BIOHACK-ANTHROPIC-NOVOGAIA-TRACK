"""Search the reference library for the spectrum that matches a query.

Two stages, because 2,000 queries against 156,000 references is too many
comparisons to do one pair at a time:

1. **Shortlist.** Every spectrum becomes a sparse vector over 1 Da-wide m/z
   bins, and one sparse matrix product scores a query against the entire
   library at once. Wide bins are deliberate: peaks our extractor measured
   from pixel positions can be off by several tenths of a Dalton, and a
   tolerance narrower than the error would simply miss the right answer.
2. **Re-score.** The shortlist is re-scored with a proper greedy peak
   matching, which is slower but far more discriminating.

The re-scoring also tries the match with the library spectrum's peaks
shifted by the difference in precursor mass. A molecule that differs from a
library compound by one substituent fragments in much the same way, with
part of its peaks displaced by exactly that mass difference, so the shifted
comparison is what finds relatives rather than exact matches.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from biohack.identify.library import Library

BIN_WIDTH = 1.0  # Da, wide enough to absorb pixel-measurement error
SHORTLIST_SIZE = 150
# How far apart two peaks may be and still count as the same peak.
# Measured against confident library matches on the real images, a peak our
# extractor read from a printed label lands within ~0.001 Da, while one
# measured from pixels scatters by ~0.05 Da (0.2 Da at the tail). A single
# tolerance has to cover the worse case and so throws away the precision of
# the better one, hence two.
MATCH_TOLERANCE = 0.45  # Da, for a peak measured from pixel positions
LABELLED_TOLERANCE = 0.02  # Da, for a peak whose m/z was printed on the figure
# Peaks at least this tall are the ones figures bother to label.
LABELLED_INTENSITY = 0.15
# A peak this close to the precursor is the survivor ion, which says little
# about structure, so it is left out of the comparison.
PRECURSOR_EXCLUSION = 1.5  # Da
# How far an analogue's precursor may sit from the query's.
ANALOGUE_WINDOW = 250.0  # Da
# Score multiplier for a hit whose precursor does not match the query's.
ANALOGUE_PENALTY = 0.75
# How much a second and third hit on the same compound add to its case.
CORROBORATION_WEIGHT = 0.15


@dataclass(frozen=True)
class Match:
    """One library hit for a query spectrum."""

    index: int  # row in the Library
    score: float  # 0-1, higher is better
    shifted: bool  # True when matched as an analogue, not an exact match


def _binned_matrix(library: Library, n_bins: int) -> sparse.csr_matrix:
    """Build the library's sparse bin matrix, rows normalised to unit length."""
    rows = np.repeat(np.arange(len(library)), np.diff(library.offsets))
    columns = np.clip((library.peak_mz / BIN_WIDTH).astype(np.int64), 0, n_bins - 1)
    # Square-rooting intensity stops one tall peak from dominating the score.
    values = np.sqrt(library.peak_intensity)
    matrix = sparse.csr_matrix(
        (values, (rows, columns)), shape=(len(library), n_bins), dtype=np.float32
    )
    matrix.sum_duplicates()
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A.ravel()
    norms[norms == 0] = 1.0
    return sparse.diags(1.0 / norms) @ matrix


class LibrarySearch:
    """Holds the library and its bin matrix, ready to answer queries."""

    def __init__(self, library: Library):
        self.library = library
        highest = float(np.nanmax(library.peak_mz)) if library.peak_mz.size else 2000.0
        self.n_bins = int(highest / BIN_WIDTH) + 2
        self.matrix = _binned_matrix(library, self.n_bins)

    def _query_vector(self, mz: np.ndarray, intensity: np.ndarray) -> np.ndarray:
        """A query peak votes for its own bin and both neighbours.

        Spreading the query, rather than the library, keeps the library
        matrix small while still matching a peak that falls just the wrong
        side of a bin edge.
        """
        vector = np.zeros(self.n_bins, np.float32)
        centre = np.clip((mz / BIN_WIDTH).astype(np.int64), 0, self.n_bins - 1)
        weight = np.sqrt(intensity).astype(np.float32)
        for offset, scale in ((0, 1.0), (-1, 0.7), (1, 0.7)):
            np.add.at(vector, np.clip(centre + offset, 0, self.n_bins - 1), weight * scale)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 0 else vector

    def search(
        self,
        mz: np.ndarray,
        intensity: np.ndarray,
        precursor: float | None = None,
        positive: bool | None = None,
        precursor_tolerance: float = 0.6,
        allow_analogues: bool = True,
        formula: str = "",
    ) -> list[Match]:
        """Return the best library matches for one query spectrum.

        A `formula` printed on the figure restricts the search to entries of
        that composition, which is a far harder constraint than any
        similarity threshold.
        """
        if mz.size == 0:
            return []

        allowed = np.ones(len(self.library), bool)
        if positive is not None:
            allowed &= self.library.positive == positive
        if precursor is not None:
            difference = np.abs(self.library.precursor_mz - precursor)
            close = difference <= precursor_tolerance
            # An analogue sits at a different precursor mass, so it has to
            # survive this filter, but only within a substituent's reach --
            # anything further away is a different molecule entirely.
            if allow_analogues:
                close |= difference <= ANALOGUE_WINDOW
            allowed &= close
        if formula:
            from biohack.identify.candidates import formula_matches

            same = np.array(
                [formula_matches(formula, str(f)) for f in self.library.formulas], bool
            )
            if same.any():
                allowed &= same
        if not allowed.any():
            return []

        rough = self.matrix @ self._query_vector(mz, intensity)
        rough[~allowed] = -1.0
        count = min(SHORTLIST_SIZE, int(allowed.sum()))
        shortlist = np.argpartition(-rough, count - 1)[:count]

        matches = []
        for index in shortlist:
            if rough[index] <= 0:
                continue
            library_mz, library_intensity = self.library.peaks(int(index))
            shift = 0.0
            if precursor is not None and np.isfinite(self.library.precursor_mz[index]):
                shift = float(self.library.precursor_mz[index]) - precursor
            score, shifted = _best_score(
                mz, intensity, library_mz, library_intensity, precursor, shift, allow_analogues
            )
            # A hit at a different precursor mass is, at best, a relative of
            # the compound we are looking at, so it has to clear a higher bar
            # than one whose precursor agrees.
            if precursor is not None and abs(shift) > precursor_tolerance:
                score *= ANALOGUE_PENALTY
                shifted = True
            matches.append(Match(int(index), score, shifted))
        matches.sort(key=lambda match: -match.score)
        return matches

    def best_compound(self, matches: list[Match]) -> Match | None:
        """Pick a compound from a shortlist, not just the single best row.

        A library often holds the same compound measured several times, at
        different collision energies. Those entries corroborate each other,
        so a compound backed by several good hits is preferred to one backed
        by a single lucky row.
        """
        if not matches:
            return None
        pooled: dict[str, list[Match]] = {}
        for match in matches:
            key = str(self.library.inchikeys[match.index]).split("-")[0]
            pooled.setdefault(key or f"row{match.index}", []).append(match)

        def strength(group: list[Match]) -> float:
            best = max(match.score for match in group)
            # Only a hit nearly as good as the best one corroborates it; a
            # tail of mediocre entries is not evidence, and compounds the
            # library happens to hold many times would otherwise always win.
            support = sum(
                match.score
                for match in sorted(group, key=lambda m: -m.score)[1:3]
                if match.score >= 0.85 * best
            )
            return best + CORROBORATION_WEIGHT * support

        best_group = max(pooled.values(), key=strength)
        return max(best_group, key=lambda match: match.score)


def _best_score(
    query_mz: np.ndarray,
    query_intensity: np.ndarray,
    library_mz: np.ndarray,
    library_intensity: np.ndarray,
    precursor: float | None,
    shift: float,
    allow_analogues: bool,
) -> tuple[float, bool]:
    """Score a query against one library spectrum, with and without a shift."""
    direct = greedy_cosine(query_mz, query_intensity, library_mz, library_intensity, precursor)
    if not allow_analogues or abs(shift) < MATCH_TOLERANCE:
        return direct, False
    # An analogue's low-mass fragments often sit unshifted while the rest
    # move, so both alignments are offered and the best peak wins each time.
    shifted = greedy_cosine(
        query_mz, query_intensity, library_mz - shift, library_intensity, precursor
    )
    if shifted > direct:
        return shifted * 0.9, True  # discounted: a relative, not the compound
    return direct, False


def greedy_cosine(
    query_mz: np.ndarray,
    query_intensity: np.ndarray,
    library_mz: np.ndarray,
    library_intensity: np.ndarray,
    precursor: float | None = None,
    tolerance: float = MATCH_TOLERANCE,
    per_peak_tolerance: bool = True,
) -> float:
    """Cosine similarity where each peak may be used in at most one pair.

    Pairs are taken in order of how much they contribute, so a tall peak
    claims its partner before a small neighbour can.

    With `per_peak_tolerance`, a tall query peak is held to a much tighter
    match than a faint one, because that is how accurately we read it: tall
    peaks carry a printed m/z, faint ones were measured off the pixels.
    """
    if query_mz.size == 0 or library_mz.size == 0:
        return 0.0
    query_weight = np.sqrt(query_intensity)
    library_weight = np.sqrt(library_intensity)
    if precursor is not None:
        query_weight = np.where(query_mz > precursor - PRECURSOR_EXCLUSION, 0.0, query_weight)
        library_weight = np.where(library_mz > precursor - PRECURSOR_EXCLUSION, 0.0, library_weight)

    norm = np.linalg.norm(query_weight) * np.linalg.norm(library_weight)
    if norm == 0:
        return 0.0

    if per_peak_tolerance:
        limits = np.where(query_intensity >= LABELLED_INTENSITY, LABELLED_TOLERANCE, tolerance)
    else:
        limits = np.full(query_mz.size, tolerance)

    # Every pair of peaks within tolerance, best contribution first.
    left = np.searchsorted(library_mz, query_mz - limits, side="left")
    right = np.searchsorted(library_mz, query_mz + limits, side="right")
    pairs = []
    for query_index in range(query_mz.size):
        for library_index in range(left[query_index], right[query_index]):
            product = query_weight[query_index] * library_weight[library_index]
            if product > 0:
                pairs.append((product, query_index, library_index))
    if not pairs:
        return 0.0
    pairs.sort(reverse=True)

    used_query = np.zeros(query_mz.size, bool)
    used_library = np.zeros(library_mz.size, bool)
    total = 0.0
    for product, query_index, library_index in pairs:
        if used_query[query_index] or used_library[library_index]:
            continue
        used_query[query_index] = used_library[library_index] = True
        total += product
    return float(total / norm)
