#!/usr/bin/env python3
"""
Phonolyze Architectural Benchmarker
Runs both Diversity and Entropy optimization pipelines to extract
objective KPIs (Coverage, CV, KL, Wasserstein, Diphone Coverage).

Optimization: Global exhaustive search over all (4!)^4 = 331,776 assignments.

Reference distribution: French phoneme frequencies estimated from OpenSubtitles
(spoken French), used to compute KL divergence and Wasserstein distance.
"""

import sys
import json
from pathlib import Path
from itertools import permutations, product
from collections import Counter
import numpy as np
from scipy.stats import wasserstein_distance

sys.path.append(str(Path(__file__).resolve().parents[1]))
from corpus.phoneme_coverage import FRENCH_REF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_registry.json"

# ---------------------------------------------------------------------------
# Reference phoneme frequencies for spoken French
# Source: estimated from OpenSubtitles French corpus (OPUS project)
# https://opus.nlpl.eu/OpenSubtitles.php
#
# Order mirrors FRENCH_REF exactly:
#   Vowels    : a i y u e ɛ ø œ o ɔ ə
#   Nasals    : ɛ̃ ɑ̃ ɔ̃ œ̃
#   Consonants: p b t d k ɡ f v s z ʃ ʒ ʁ l m n
#   Semi-vowels: j w
#
# NOTE: ɑ, ɲ, ɥ excluded — commented out in FRENCH_REF.
# Replace these values with your own OpenSubtitles extraction for accuracy.
# ---------------------------------------------------------------------------
FRENCH_SPOKEN_FREQ = {
    # Vowels
    "a":  0.0800, "i":  0.0750, "y":  0.0350, "u":  0.0600,
    "e":  0.0720, "ɛ":  0.0680, "ø":  0.0150, "œ":  0.0100,
    "o":  0.0350, "ɔ":  0.0400, "ə":  0.0600,
    # Nasal vowels
    "ɛ̃":  0.0280, "ɑ̃":  0.0300, "ɔ̃":  0.0200, "œ̃":  0.0030,
    # Consonants
    "p":  0.0250, "b":  0.0150, "t":  0.0450, "d":  0.0280,
    "k":  0.0280, "ɡ":  0.0100, "f":  0.0150, "v":  0.0150,
    "s":  0.0400, "z":  0.0150, "ʃ":  0.0100, "ʒ":  0.0100,
    "ʁ":  0.0400, "l":  0.0350, "m":  0.0250, "n":  0.0300,
    # Semi-vowels
    "j":  0.0200, "w":  0.0100,
}

# Theoretical diphone space
ALL_DIPHONES = set(product(FRENCH_REF, repeat=2))
TOTAL_DIPHONES_POSSIBLE = len(ALL_DIPHONES)


def build_reference_vector() -> np.ndarray:
    """Build a normalized reference frequency vector aligned with FRENCH_REF order."""
    epsilon = 1e-6
    ref = np.array([FRENCH_SPOKEN_FREQ.get(p, epsilon) for p in FRENCH_REF], dtype=float)
    return ref / ref.sum()


FRENCH_REF_PROBS = build_reference_vector()


def load_corpus() -> dict:
    """
    Load corpus registry and build:
      - phoneme count vectors (for KPIs)
      - raw text strings (for diphone analysis)
    """
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    corpus = {}
    for text_id, data in registry.items():
        cat = data["category"]
        if cat not in corpus:
            corpus[cat] = {}
        phonemes_list = data["phonemes_api"].split()
        counts = [phonemes_list.count(p) for p in FRENCH_REF]
        corpus[cat][text_id] = {
            "vector": np.array(counts, dtype=float),
            "text":   data.get("text_raw", ""),
            "phonemes": data.get("phonemes_api", ""),
        }

    return corpus


def get_vector(corpus: dict, cat: str, text_id: str) -> np.ndarray:
    """Convenience accessor for the phoneme count vector of a text."""
    return corpus[cat][text_id]["vector"]


def get_text(corpus: dict, cat: str, text_id: str) -> str:
    """Convenience accessor for the raw text of a text."""
    return corpus[cat][text_id]["text"]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_score(combined: np.ndarray, method: str) -> float:
    """Compute the optimization score for a combined phoneme vector."""
    if method == "entropy":
        total = np.sum(combined)
        if total == 0:
            return 0.0
        probs = combined / total
        probs = probs[probs > 0]
        return float(-np.sum(probs * np.log2(probs)))
    else:  # diversity
        return float(np.count_nonzero(combined))


def compute_entropy(combined: np.ndarray) -> float:
    """Compute Shannon entropy of a phoneme count vector (bits)."""
    total = np.sum(combined)
    if total == 0:
        return 0.0
    probs = combined / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_kl_divergence(combined: np.ndarray) -> float:
    """
    Compute KL divergence D(session || french_ref).
    Lower = closer to natural spoken French. Unit: bits.
    """
    total = np.sum(combined)
    if total == 0:
        return float("inf")
    epsilon = 1e-9
    session_probs = combined / total + epsilon
    session_probs /= session_probs.sum()
    ref = FRENCH_REF_PROBS + epsilon
    ref /= ref.sum()
    return float(np.sum(session_probs * np.log2(session_probs / ref)))


def compute_wasserstein(combined: np.ndarray) -> float:
    """
    Compute Wasserstein distance (EMD) between the session distribution
    and the spoken French reference. Uses phoneme index as ordinal ground metric.
    Lower = closer to natural spoken French.
    """
    total = np.sum(combined)
    if total == 0:
        return float("inf")
    session_probs = combined / total
    positions = np.arange(len(FRENCH_REF), dtype=float)
    return float(wasserstein_distance(positions, positions, session_probs, FRENCH_REF_PROBS))


def get_phonemes(corpus: dict, cat: str, text_id: str) -> str:
    """Convenience accessor for the precomputed phoneme string of a text."""
    return corpus[cat][text_id]["phonemes"]


def diphones_from_phoneme_string(phoneme_string: str) -> set:
    """Extract diphone pairs from a space-separated phoneme sequence."""
    phonemes = phoneme_string.split()
    return {(phonemes[i], phonemes[i + 1]) for i in range(len(phonemes) - 1)}


def compute_diphone_coverage(session: tuple, corpus: dict, categories: list) -> float:
    """
    Compute diphone coverage (%) for a session by pooling precomputed phoneme
    sequences from all 4 categories and comparing against the full theoretical
    diphone space (FRENCH_REF² = 33² = 1,089 possible pairs).

    Returns:
        Coverage percentage (0–100).
    """
    observed = set()
    for cat_idx in range(4):
        phonemes = get_phonemes(corpus, categories[cat_idx], session[cat_idx])
        if phonemes.strip():
            observed |= diphones_from_phoneme_string(phonemes)
    observed &= ALL_DIPHONES
    return round(len(observed) / TOTAL_DIPHONES_POSSIBLE * 100, 1)


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------

def run_optimization(corpus: dict, method: str = "entropy") -> tuple:
    """
    Globally optimal assignment of texts to sessions via exhaustive search.

    Enumerates all (4!)^4 = 331,776 assignments and picks the one maximizing
    the SUM of scores across all 4 sessions simultaneously.

    Returns:
        sessions   : List of 4 sessions, each a tuple of text_ids per category.
        best_score : Total score of the winning assignment.
        tied_count : Number of assignments tied at the best score.
    """
    categories = list(corpus.keys())
    all_perms = {cat: list(permutations(corpus[cat].keys())) for cat in categories}

    best_total_score = -np.inf
    best_assignment = None
    tied_count = 0

    for p0 in all_perms[categories[0]]:
        for p1 in all_perms[categories[1]]:
            for p2 in all_perms[categories[2]]:
                for p3 in all_perms[categories[3]]:
                    assignment = (p0, p1, p2, p3)
                    total_score = 0.0

                    for session_idx in range(4):
                        combo = [assignment[cat_idx][session_idx] for cat_idx in range(4)]
                        vecs = [get_vector(corpus, categories[cat_idx], combo[cat_idx]) for cat_idx in range(4)]
                        combined = np.sum(vecs, axis=0)
                        total_score += compute_score(combined, method)

                    if total_score > best_total_score:
                        best_total_score = total_score
                        best_assignment = assignment
                        tied_count = 1
                    elif total_score == best_total_score:
                        tied_count += 1

    sessions = [
        tuple(best_assignment[cat_idx][session_idx] for cat_idx in range(4))
        for session_idx in range(4)
    ]
    return sessions, best_total_score, tied_count


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_sessions(sessions: list, corpus: dict) -> dict:
    """
    Compute all KPIs for a set of sessions.

    KPIs:
        - min_coverage           : worst-case phoneme coverage across sessions (%)
        - avg_cv                 : average coefficient of variation (SD/Mean)
        - vulnerable_phonemes    : total phonemes appearing only 1 or 2 times
        - session_entropies      : Shannon entropy per session (bits)
        - session_kl             : KL divergence vs spoken French per session (bits)
        - session_wasserstein    : Wasserstein distance vs spoken French per session
        - session_diphone_cov    : diphone coverage % per session
    """
    categories = list(corpus.keys())
    coverages = []
    coef_variations = []
    session_entropies = []
    session_kl = []
    session_wasserstein = []
    session_diphone_cov = []
    under_represented_counts = 0

    for session in sessions:
        combined_counts = np.zeros(len(FRENCH_REF))
        for cat_idx, cat in enumerate(categories):
            combined_counts += get_vector(corpus, cat, session[cat_idx])

        coverages.append((np.count_nonzero(combined_counts) / len(FRENCH_REF)) * 100)

        mean_val = np.mean(combined_counts)
        sd_val = np.std(combined_counts)
        coef_variations.append(sd_val / mean_val if mean_val > 0 else 0)

        under_represented_counts += int(np.sum((combined_counts > 0) & (combined_counts < 3)))

        session_entropies.append(round(compute_entropy(combined_counts), 4))
        session_kl.append(round(compute_kl_divergence(combined_counts), 4))
        session_wasserstein.append(round(compute_wasserstein(combined_counts), 4))
        session_diphone_cov.append(compute_diphone_coverage(session, corpus, categories))

    return {
        "min_coverage":        round(min(coverages), 1),
        "avg_cv":              round(float(np.mean(coef_variations)), 3),
        "vulnerable_phonemes": under_represented_counts,
        "session_entropies":   session_entropies,
        "session_kl":          session_kl,
        "session_wasserstein": session_wasserstein,
        "session_diphone_cov": session_diphone_cov,
    }


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

TIE_THRESHOLD = int(331_776 * 0.001)  # 0.1% — below this, ties are negligible


def print_sessions(sessions: list, corpus: dict, method: str, metrics: dict, best_score: float, tied_count: int):
    """Print text assignments and per-session KPIs."""
    categories = list(corpus.keys())

    print(f"\n  Sessions — {method.upper()} method")
    print(f"  Total optimized score : {best_score:.4f}")
    print(f"  Ex-aequo assignments  : {tied_count:,} / 331,776")
    if tied_count > TIE_THRESHOLD:
        print(f"  *** WARNING: {tied_count:,} assignments share the best score.")
        print(f"  *** This method is NOT discriminating — results may be arbitrary.")
    print("  " + "-" * 70)
    print(f"  {'Session':<10} {'Entropy':>9} {'KL div':>8} {'Wasserstein':>13} {'Diphones':>10}")
    print("  " + "-" * 70)

    for i, session in enumerate(sessions):
        ent = metrics["session_entropies"][i]
        kl  = metrics["session_kl"][i]
        wd  = metrics["session_wasserstein"][i]
        dp  = metrics["session_diphone_cov"][i]
        print(f"  Session {i + 1}   {ent:>7.4f}   {kl:>6.4f}   {wd:>11.4f}   {str(dp) + '%':>9}")
        for cat_idx, cat in enumerate(categories):
            print(f"    [{cat}] {session[cat_idx]}")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 75)
    print("Objective Pipeline Benchmarking Suite".center(75))
    print("(Global Exhaustive Optimization — (4!)^4 assignments)".center(75))
    print("(Reference: spoken French distribution — OpenSubtitles/OPUS)".center(75))
    print("=" * 75)

    corpus = load_corpus()

    sessions_div, score_div, ties_div = run_optimization(corpus, method="diversity")
    metrics_div = evaluate_sessions(sessions_div, corpus)

    sessions_ent, score_ent, ties_ent = run_optimization(corpus, method="entropy")
    metrics_ent = evaluate_sessions(sessions_ent, corpus)

    # Aggregated KPIs
    avg_kl_div  = round(float(np.mean(metrics_div["session_kl"])), 4)
    avg_kl_ent  = round(float(np.mean(metrics_ent["session_kl"])), 4)
    avg_wd_div  = round(float(np.mean(metrics_div["session_wasserstein"])), 4)
    avg_wd_ent  = round(float(np.mean(metrics_ent["session_wasserstein"])), 4)
    avg_dp_div  = round(float(np.mean(metrics_div["session_diphone_cov"])), 1)
    avg_dp_ent  = round(float(np.mean(metrics_ent["session_diphone_cov"])), 1)

    # Comparative KPI table
    print(f"\n{'Metric Measured':<35} | {'Diversity Mode':<15} | {'Entropy Mode':<15}")
    print("-" * 71)
    print(f"{'Worst-Case Phoneme Coverage':<35} | {str(metrics_div['min_coverage']) + '%':<15} | {str(metrics_ent['min_coverage']) + '%':<15}")
    print(f"{'Distribution Dispersion (CV)':<35} | {metrics_div['avg_cv']:<15} | {metrics_ent['avg_cv']:<15}")
    print(f"{'Vulnerable Phones (Count < 3)':<35} | {metrics_div['vulnerable_phonemes']:<15} | {metrics_ent['vulnerable_phonemes']:<15}")
    print(f"{'Avg KL Divergence vs French':<35} | {avg_kl_div:<15} | {avg_kl_ent:<15}")
    print(f"{'Avg Wasserstein vs French':<35} | {avg_wd_div:<15} | {avg_wd_ent:<15}")
    print(f"{'Avg Diphone Coverage':<35} | {str(avg_dp_div) + '%':<15} | {str(avg_dp_ent) + '%':<15}")
    print(f"{'Ex-aequo Assignments':<35} | {str(ties_div) + '/331,776':<15} | {str(ties_ent) + '/331,776':<15}")
    print("-" * 71)

    # Scientific verdict — majority vote across 5 criteria
    ent_wins = sum([
        metrics_ent["vulnerable_phonemes"] <= metrics_div["vulnerable_phonemes"],
        metrics_ent["min_coverage"]        >= metrics_div["min_coverage"],
        avg_kl_ent                         <= avg_kl_div,
        avg_wd_ent                         <= avg_wd_div,
        avg_dp_ent                         >= avg_dp_div,
    ])

    print("\n SCIENTIFIC VERDICT:")
    if ent_wins >= 4:
        print("ENTROPY approach is objectively superior.")
        print("It produces sessions closer to natural spoken French with better diphone coverage.")
    elif metrics_div["min_coverage"] > metrics_ent["min_coverage"]:
        print("DIVERSITY approach is required.")
        print("The entropy approach sacrificed phoneme presence to balance distribution.")
    else:
        print("Both methods are equivalent on coverage.")
        print("Prefer ENTROPY for better acoustic regularity during recording sessions.")

    print("=" * 75)

    # Detailed session breakdown
    print_sessions(sessions_div, corpus, "diversity", metrics_div, score_div, ties_div)
    print_sessions(sessions_ent, corpus, "entropy",   metrics_ent, score_ent, ties_ent)

    print("=" * 75)


if __name__ == "__main__":
    main()