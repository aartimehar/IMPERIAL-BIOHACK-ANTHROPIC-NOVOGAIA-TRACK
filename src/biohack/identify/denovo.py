"""What a spectrum says on its own, with no library and no candidate list.

The first step towards a molecule nobody has measured before, as set out in
`submission_files/proposal.md`: pin down the molecular formula, then see how
the fragments fit inside it.

1. **Formulas that fit the precursor.** Every composition of C, H, N, O, P,
   S, F, Cl and Br within the mass tolerance, kept only if it could be a real
   neutral molecule: a whole, non-negative number of rings plus double bonds,
   and element ratios inside the "seven golden rules" (Kind & Fiehn, 2007).
2. **Fragments as sub-formulas.** For each surviving formula, each strong
   peak is assigned a sub-formula of it, if one fits. A formula that can
   account for the fragments is more believable than one that only fits the
   precursor. This is the idea behind SIRIUS, in miniature.
3. **Losses between fragments.** Differences that are a named neutral loss
   (water, CO2, a hexose...) link the fragments into a rough tree.

Exact masses matter here. A printed peak label is good to well under a
millidalton, but a peak measured from pixels is off by tenths, which is
useless for formulas, so fragments are only assigned tightly when we know
the peak's mass was printed.

The isotope pattern (M+1, M+2), which would confirm Cl, Br or S at a glance,
is not on these figures: an MS/MS spectrum isolates the precursor first.

    uv run python -m biohack.identify.denovo --evaluate
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

ELEMENT_MASS = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.99491461956,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
}
HILL = ("C", "H", "Br", "Cl", "F", "N", "O", "P", "S")
PROTON = 1.007276
# Ion types worth trying when the figure does not print one.
ADDUCT_MASS = {
    "[M+H]+": PROTON,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M-H]-": -PROTON,
    "[M+Cl]-": 34.969402,
}
# Element ranges searched. The rarer elements are capped low, which covers
# nearly all natural products and keeps the search to a fraction of a second.
MAX_ATOMS = {"C": 100, "N": 12, "O": 40, "S": 3, "P": 2, "F": 4, "Cl": 3, "Br": 2}
# "Seven golden rules": the most extreme element ratios seen in real molecules.
MAX_RATIO_TO_C = {"H": 3.1, "N": 1.3, "O": 1.2, "P": 0.3, "S": 0.8, "F": 1.5, "Cl": 0.8, "Br": 0.8}
MIN_H_TO_C = 0.1

PRINTED_FRAGMENT_TOLERANCE = 0.005  # Da: a mass read from a printed label
PIXEL_FRAGMENT_TOLERANCE = 0.05  # Da: a mass measured from the axis
MAX_PEAKS = 20  # strongest peaks considered
FORMULAS_SCORED = 80  # nearest formulas per adduct that get fragment-checked
# Prior, in units of "fraction of fragment intensity explained". Most natural
# products are C, H, N and O only, and [M+H]+ / [M-H]- are the usual ions, so
# an exotic composition must explain clearly more before it ranks first.
RARE_ELEMENTS = ("P", "S", "F", "Cl", "Br")
PENALTY_PER_RARE_ELEMENT = 0.06
PENALTY_PER_RARE_ATOM = 0.02
PENALTY_SECONDARY_ADDUCT = 0.04
PENALTY_FULL_TOLERANCE = 0.05  # at the edge of the mass window

NEUTRAL_LOSSES = {
    "H2O": "water",
    "NH3": "ammonia",
    "CO": "carbon monoxide",
    "CO2": "carbon dioxide",
    "CH2O": "formaldehyde",
    "CH2O2": "formic acid",
    "CH4O": "methanol",
    "C2H2O": "ketene",
    "C2H4O2": "acetic acid",
    "C3H9N": "trimethylamine",
    "HCl": "HCl",
    "HBr": "HBr",
    "HF": "HF",
    "H3PO4": "phosphoric acid",
    "HPO3": "metaphosphate",
    "SO3": "SO3",
    "H2S": "H2S",
    "CH5N": "methylamine",
    "C5H8O4": "pentose",
    "C6H10O4": "deoxyhexose",
    "C6H10O5": "hexose",
    "C6H8O6": "glucuronic acid",
    "C12H20O10": "two hexoses",
    "C6H6O3": "caffeoyl-type (C6H6O3)",
    "C9H6O3": "coumaroyl / caffeoyl",
    "C2H5N": "C2H5N",
    "C2H4": "ethylene",
    "C3H6": "propene",
    "C4H8": "butene",
}


def format_formula(counts: dict[str, int]) -> str:
    """Hill-order formula text: C, H, then the rest alphabetically."""
    return "".join(f"{e}{counts[e] if counts[e] != 1 else ''}" for e in HILL if counts.get(e))


def parse_formula(text: str) -> dict[str, int]:
    import re

    counts: dict[str, int] = {}
    for element, count in re.findall(r"([A-Z][a-z]?)(\d*)", text or ""):
        counts[element] = counts.get(element, 0) + int(count or 1)
    return counts


def rdbe(counts: dict[str, int]) -> float:
    """Rings plus double bonds, counting P as trivalent and halogens as H."""
    halogens = counts.get("F", 0) + counts.get("Cl", 0) + counts.get("Br", 0)
    return counts.get("C", 0) + 1 + (counts.get("N", 0) + counts.get("P", 0) - counts.get("H", 0) - halogens) / 2


def mass_of(counts: dict[str, int]) -> float:
    return sum(ELEMENT_MASS[e] * n for e, n in counts.items())


@lru_cache(maxsize=1)
def _cno_grid():
    c, n, o = np.meshgrid(
        np.arange(MAX_ATOMS["C"] + 1), np.arange(MAX_ATOMS["N"] + 1), np.arange(MAX_ATOMS["O"] + 1), indexing="ij"
    )
    c, n, o = c.ravel(), n.ravel(), o.ravel()
    mass = c * ELEMENT_MASS["C"] + n * ELEMENT_MASS["N"] + o * ELEMENT_MASS["O"]
    return c, n, o, mass


def _others():
    for s in range(MAX_ATOMS["S"] + 1):
        for p in range(MAX_ATOMS["P"] + 1):
            for f in range(MAX_ATOMS["F"] + 1):
                for cl in range(MAX_ATOMS["Cl"] + 1):
                    for br in range(MAX_ATOMS["Br"] + 1):
                        if f + cl + br > 4:
                            continue
                        yield {"S": s, "P": p, "F": f, "Cl": cl, "Br": br}


def formulas_for_mass(neutral_mass: float, tolerance: float, limit: int = 400) -> list[tuple[dict[str, int], float]]:
    """Plausible neutral formulas within `tolerance` Da, nearest first."""
    c, n, o, cno_mass = _cno_grid()
    hits = []
    for other in _others():
        other_mass = sum(ELEMENT_MASS[e] * k for e, k in other.items())
        rest = neutral_mass - other_mass - cno_mass
        h = np.rint(rest / ELEMENT_MASS["H"])
        error = rest - h * ELEMENT_MASS["H"]
        halogens = other["F"] + other["Cl"] + other["Br"]
        ring_db = c + 1 + (n + other["P"] - h - halogens) / 2
        keep = (h >= 0) & (np.abs(error) <= tolerance) & (c >= 1) & (ring_db >= 0)
        keep &= (ring_db == np.floor(ring_db))  # a neutral, even-electron molecule
        keep &= (h <= MAX_RATIO_TO_C["H"] * c) & (h >= MIN_H_TO_C * c)
        keep &= (n <= MAX_RATIO_TO_C["N"] * c) & (o <= MAX_RATIO_TO_C["O"] * c)
        for element, count in other.items():
            if count:
                keep &= count <= MAX_RATIO_TO_C[element] * c
        for i in np.flatnonzero(keep):
            counts = {"C": int(c[i]), "H": int(h[i]), "N": int(n[i]), "O": int(o[i]), **other}
            hits.append(({k: v for k, v in counts.items() if v}, float(-error[i])))
    hits.sort(key=lambda item: abs(item[1]))
    return hits[:limit]


def _subformula_grid(parent: dict[str, int]):
    """Every heavy-atom combination no larger than the parent's, with its mass."""
    elements = [e for e in HILL if e != "H" and parent.get(e)]
    axes = np.meshgrid(*[np.arange(parent[e] + 1) for e in elements], indexing="ij")
    counts = np.stack([a.ravel() for a in axes], axis=1) if elements else np.zeros((1, 0), int)
    masses = counts @ np.array([ELEMENT_MASS[e] for e in elements]) if elements else np.zeros(1)
    return elements, counts, masses


def assign_fragments(parent: dict[str, int], fragment_neutral: np.ndarray, tolerances: np.ndarray):
    """Best sub-formula of `parent` for each fragment (as a neutral mass), or None."""
    elements, counts, masses = _subformula_grid(parent)
    h_max = parent.get("H", 0) + 1
    out = []
    for target, tolerance in zip(fragment_neutral, tolerances):
        rest = target - masses
        h = np.rint(rest / ELEMENT_MASS["H"])
        error = rest - h * ELEMENT_MASS["H"]
        ok = (h >= 0) & (h <= h_max) & (np.abs(error) <= tolerance)
        if ok.any():
            # Rings plus double bonds may be half-integer: fragments can be radicals.
            idx = np.flatnonzero(ok)
            candidates = []
            for i in idx:
                sub = {e: int(k) for e, k in zip(elements, counts[i]) if k}
                sub["H"] = int(h[i])
                if rdbe(sub) >= -0.5 and sum(sub.values()) > 0:
                    candidates.append((abs(float(error[i])), sub, float(error[i])))
            if candidates:
                _, sub, err = min(candidates, key=lambda c: (c[0], rdbe(c[1]) % 1))
                out.append((sub, -err))
                continue
        out.append(None)
    return out


@dataclass
class DenovoQuery:
    precursor: float
    precursor_text: str  # as printed, to read its precision off
    stated: bool
    positive: bool | None
    adduct: str  # printed adduct, if any
    formula: str  # printed formula, if any
    mz: np.ndarray
    intensity: np.ndarray
    printed: np.ndarray  # bool per peak: mass came from a printed label


def _precursor_tolerance(query: DenovoQuery) -> float:
    decimals = len(query.precursor_text.split(".")[1]) if "." in query.precursor_text else 0
    printed = 0.5 * 10 ** (-decimals) if query.stated and decimals else 0.0
    if not query.stated:
        return 0.02  # the heaviest peak stood in for a precursor
    return max(10e-6 * query.precursor, 0.002, printed)


def _adducts(query: DenovoQuery) -> list[str]:
    if query.adduct in ADDUCT_MASS:
        return [query.adduct]
    if query.positive is True:
        return ["[M+H]+", "[M+Na]+"]
    if query.positive is False:
        return ["[M-H]-"]
    return ["[M+H]+", "[M-H]-"]


def _prior(counts: dict[str, int], adduct_rank: int, error: float, tolerance: float) -> float:
    rare = [e for e in RARE_ELEMENTS if counts.get(e)]
    return -(
        PENALTY_PER_RARE_ELEMENT * len(rare)
        + PENALTY_PER_RARE_ATOM * sum(counts[e] for e in rare)
        + PENALTY_SECONDARY_ADDUCT * (adduct_rank > 0)
        + PENALTY_FULL_TOLERANCE * min(1.0, abs(error) / tolerance)
    )


def analyse(query: DenovoQuery, top: int = 8) -> dict:
    """Formulas that fit, how well each explains the fragments, and the losses."""
    if query.formula and not query.stated:
        # No precursor printed, but a formula was: it is the better anchor.
        counts = parse_formula(query.formula.rstrip("+-"))
        if counts and not set(counts) - set(ELEMENT_MASS):
            adduct = _adducts(query)[0]
            query.precursor = mass_of(counts) + ADDUCT_MASS[adduct]
            query.precursor_text, query.stated, query.adduct = f"{query.precursor:.4f}", True, adduct
            result = analyse(query, top)
            result["anchored_on_printed_formula"] = True
            return result
    tolerance = _precursor_tolerance(query)
    order = np.argsort(-query.intensity)
    keep = [i for i in order if query.mz[i] < query.precursor - 0.5][:MAX_PEAKS]
    printed = query.printed[keep]
    peak_mz, peak_int = query.mz[keep], query.intensity[keep]
    exact_only = printed.sum() >= 3
    if exact_only:
        peak_mz, peak_int, printed = peak_mz[printed], peak_int[printed], printed[printed]
    frag_tol = np.where(printed, PRINTED_FRAGMENT_TOLERANCE, PIXEL_FRAGMENT_TOLERANCE)
    weights = np.sqrt(np.maximum(peak_int, 0))

    results = []
    considered = 0
    for adduct_rank, adduct in enumerate(_adducts(query)):
        neutral = query.precursor - ADDUCT_MASS[adduct]
        positive = adduct.endswith("+")
        formulas = formulas_for_mass(neutral, tolerance)
        considered += len(formulas)
        # Fragments keep the charge carrier; Na adducts usually keep the Na,
        # which this does not model, so they are judged on the proton route.
        fragment_neutral = peak_mz - (PROTON if positive else -PROTON)
        for counts, error in formulas[:FORMULAS_SCORED]:
            assigned = assign_fragments(counts, fragment_neutral, frag_tol)
            explained = sum(w for w, a in zip(weights, assigned) if a) / weights.sum() if weights.size else 0.0
            score = explained + _prior(counts, adduct_rank, error, tolerance)
            results.append((explained, score, counts, error, adduct, assigned))
    results.sort(key=lambda r: -r[1])

    printed_rank = None
    if query.formula:
        target = parse_formula(query.formula)
        for rank, r in enumerate(results, 1):
            diff = {e: r[2].get(e, 0) - target.get(e, 0) for e in set(r[2]) | set(target)}
            if all(v == 0 for e, v in diff.items() if e != "H") and abs(diff.get("H", 0)) <= 1:
                printed_rank = rank
                break

    rows = []
    for explained, score, counts, error, adduct, assigned in results[:top]:
        rows.append(
            {
                "score": round(float(score), 3),
                "formula": format_formula(counts),
                "adduct": adduct,
                "error_mda": round(error * 1000, 2),
                "error_ppm": round(error / query.precursor * 1e6, 1),
                "rdbe": rdbe(counts),
                "explained": round(float(explained), 3),
            }
        )

    tree = None
    if results:
        explained, _, counts, error, adduct, assigned = results[0]
        tree = _tree(counts, adduct, peak_mz, peak_int, assigned, printed)

    return {
        "precursor": query.precursor,
        "precursor_stated": query.stated,
        "tolerance_da": tolerance,
        "adducts_tried": _adducts(query),
        "anchored_on_printed_formula": False,
        "formulas_considered": considered,
        "formulas": rows,
        "printed_formula": query.formula or None,
        "printed_formula_rank": printed_rank,
        "fragments_from": "printed labels only"
        if exact_only
        else f"{int(printed.sum())} from printed labels, matched to {PRINTED_FRAGMENT_TOLERANCE * 1000:g} mDa; "
        f"{int((~printed).sum())} measured from pixels, matched loosely",
        "peaks_used": int(len(peak_mz)),
        "tree": tree,
    }


def _tree(parent, adduct, peak_mz, peak_int, assigned, printed):
    """Fragments of the best formula, and the named losses linking them."""
    positive = adduct.endswith("+")
    nodes = [{"mz": None, "formula": format_formula(parent), "role": "precursor", "loss": None}]
    for mz, inten, a, exact in zip(peak_mz, peak_int, assigned, printed):
        if a is None:
            nodes.append({"mz": float(mz), "intensity": float(inten), "formula": None, "exact": bool(exact)})
            continue
        sub, err = a
        loss = {e: parent.get(e, 0) - sub.get(e, 0) for e in set(parent) | set(sub)}
        loss_text = format_formula({e: v for e, v in loss.items() if v > 0}) if all(v >= 0 for v in loss.values()) else ""
        ion = dict(sub)
        ion["H"] = ion.get("H", 0) + (1 if positive else -1)
        nodes.append(
            {
                "mz": float(mz),
                "intensity": float(inten),
                "formula": format_formula(ion) + ("+" if positive else "-"),
                "error_mda": round(err * 1000, 2),
                "rdbe": rdbe(sub),
                "loss": loss_text,
                "loss_name": NEUTRAL_LOSSES.get(loss_text),
                "exact": bool(exact),
            }
        )
    # Losses between fragments: a named neutral separating two assigned peaks.
    edges = []
    named = [(i, n) for i, n in enumerate(nodes) if n.get("formula")]
    for i, a in named:
        for j, b in named:
            if i == j or (a["mz"] is not None and b["mz"] is not None and a["mz"] <= b["mz"]):
                continue
            if b["mz"] is None:
                continue
            fa = parse_formula(a["formula"].rstrip("+-")) if a["mz"] is not None else _ion(parent, positive)
            fb = parse_formula(b["formula"].rstrip("+-"))
            diff = {e: fa.get(e, 0) - fb.get(e, 0) for e in set(fa) | set(fb)}
            if any(v < 0 for v in diff.values()):
                continue
            text = format_formula({e: v for e, v in diff.items() if v})
            if text in NEUTRAL_LOSSES:
                edges.append({"from": a["mz"], "to": b["mz"], "loss": text, "name": NEUTRAL_LOSSES[text]})
    edges.sort(key=lambda e: (-(e["from"] or 1e9), -e["to"]))
    return {"nodes": nodes, "edges": edges[:24]}


def _ion(parent, positive):
    ion = dict(parent)
    ion["H"] = ion.get("H", 0) + (1 if positive else -1)
    return ion


# ---------------------------------------------------------------- evaluation

EVALUATION_PATH = Path("outputs/denovo_eval.json")


def evaluate(library, n_spectra: int = 200, seed: int = 0) -> dict:
    """How often the true formula ranks first, using library spectra as truth.

    Strong peaks keep their exact mass (they would carry a printed label);
    the rest are dropped, as they would only be measured from pixels.
    """
    from biohack.identify.search import LABELLED_INTENSITY

    rng = np.random.default_rng(seed)
    adducts = np.isin(library.adducts, ["[M+H]+", "[M-H]-"])
    usable = np.flatnonzero(np.isfinite(library.precursor_mz) & adducts & (library.precursor_mz < 1000))
    ranks = []
    for index in rng.choice(usable, size=min(n_spectra, usable.size), replace=False):
        mz, intensity = library.peaks(int(index))
        if mz.size < 3:
            continue
        truth = parse_formula(str(library.formulas[index]).rstrip("+-"))
        if not truth or set(truth) - set(ELEMENT_MASS) or any(truth.get(e, 0) > m for e, m in MAX_ATOMS.items()):
            continue
        precursor = float(library.precursor_mz[index])
        query = DenovoQuery(
            precursor, f"{precursor:.4f}", True, bool(library.positive[index]), str(library.adducts[index]),
            "", mz, intensity, intensity >= LABELLED_INTENSITY,
        )
        query.formula = format_formula(truth)
        ranks.append(analyse(query)["printed_formula_rank"])
    n = len(ranks)
    found = [r for r in ranks if r is not None]
    return {
        "spectra": n,
        "top1": sum(r == 1 for r in found) / n if n else 0.0,
        "top5": sum(r <= 5 for r in found) / n if n else 0.0,
        "in_list": len(found) / n if n else 0.0,
        "method": "library [M+H]+/[M-H]- spectra under 1,000 Da; printed adduct and precursor to 4 decimals; "
        "only peaks of at least the labelling threshold kept, at their exact mass",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Formula-first analysis without a database.")
    parser.add_argument("--evaluate", action="store_true", help="rank the true formula on held-out library spectra")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--library", type=Path, default=Path("data/ms_database/library.mgf"))
    arguments = parser.parse_args()
    if not arguments.evaluate:
        parser.print_help()
        return
    from biohack.identify.library import load_index

    result = evaluate(load_index(arguments.library), n_spectra=arguments.n)
    print(f"{result['spectra']} spectra: true formula ranked first {result['top1']:.1%}, "
          f"top five {result['top5']:.1%}, found at all {result['in_list']:.1%}")
    EVALUATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    EVALUATION_PATH.write_text(json.dumps(result, indent=1))
    print(f"wrote {EVALUATION_PATH}")


if __name__ == "__main__":
    main()
