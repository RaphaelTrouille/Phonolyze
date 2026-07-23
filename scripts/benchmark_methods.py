#!/usr/bin/env python3
"""
Phonolyze Architectural Benchmarker
Compares Entropy vs Joint Entropy+Diphone optimization pipelines.

Optimization: Global exhaustive search over all (4!)^4 = 331,776 assignments.
Performance: Pre-calculated phoneme vectors and diphone bitmasks.

Methods:
    entropy         — maximize Shannon entropy of phoneme distribution per session
    entropy_diphone — maximize weighted sum of entropy + diphone coverage
                      controlled by alpha parameter (0 = diphones only, 1 = entropy only)
"""

import sys
import json
from pathlib import Path
from itertools import permutations, product
import numpy as np
from scipy.stats import wasserstein_distance

sys.path.append(str(Path(__file__).resolve().parents[1]))
from corpus.phoneme_coverage import FRENCH_REF

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_registry.json"

# ---------------------------------------------------------------------------
# Reference distribution — spoken French (OpenSubtitles approximation)
# Replace with real corpus frequencies when available.
# ---------------------------------------------------------------------------
FRENCH_SPOKEN_FREQ = {
    "a":  0.0800, "i":  0.0750, "y":  0.0350, "u":  0.0600,
    "e":  0.0720, "ɛ":  0.0680, "ø":  0.0150, "œ":  0.0100,
    "o":  0.0350, "ɔ":  0.0400, "ə":  0.0600,
    "ɛ̃":  0.0280, "ɑ̃":  0.0300, "ɔ̃":  0.0200, "œ̃":  0.0030,
    "p":  0.0250, "b":  0.0150, "t":  0.0450, "d":  0.0280,
    "k":  0.0280, "ɡ":  0.0100, "f":  0.0150, "v":  0.0150,
    "s":  0.0400, "z":  0.0150, "ʃ":  0.0100, "ʒ":  0.0100,
    "ʁ":  0.0400, "l":  0.0350, "m":  0.0250, "n":  0.0300,
    "j":  0.0200, "w":  0.0100,
}

# Theoretical max entropy for normalization: log2(N phonemes)
MAX_ENTROPY = np.log2(len(FRENCH_REF))

# Diphone index mapping for fast set operations
ALL_DIPHONES     = sorted(product(FRENCH_REF, repeat=2))
DIPHONE_TO_INDEX = {dp: idx for idx, dp in enumerate(ALL_DIPHONES)}
TOTAL_DIPHONES   = len(ALL_DIPHONES)  # 33^2 = 1,089


def build_reference_vector() -> np.ndarray:
    epsilon = 1e-6
    ref = np.array([FRENCH_SPOKEN_FREQ.get(p, epsilon) for p in FRENCH_REF], dtype=float)
    return ref / ref.sum()


FRENCH_REF_PROBS = build_reference_vector()


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------

def load_corpus() -> dict:
    """
    Load corpus and pre-compute per-text phoneme vectors and diphone index sets.
    Pre-computation avoids redundant work inside the 331,776-iteration optimizer.
    """
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        registry = json.load(f)

    corpus = {}
    for text_id, data in registry.items():
        cat = data["category"]
        if cat not in corpus:
            corpus[cat] = {}

        phonemes_list = data["phonemes_api"].split()

        # Phoneme count vector aligned with FRENCH_REF
        counts = [phonemes_list.count(p) for p in FRENCH_REF]

        # Diphone index set — only pairs where both phonemes are in FRENCH_REF
        diphones_set = frozenset(
            DIPHONE_TO_INDEX[pair]
            for i in range(len(phonemes_list) - 1)
            if (pair := (phonemes_list[i], phonemes_list[i + 1])) in DIPHONE_TO_INDEX
        )

        corpus[cat][text_id] = {
            "vector":       np.array(counts, dtype=float),
            "diphones_set": diphones_set,
        }

    return corpus


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def compute_score(combined_vector: np.ndarray, combined_diphones: frozenset, method: str, alpha: float) -> float:
    """
    Compute session score.

    entropy         : Shannon entropy of phoneme distribution (normalized 0-1)
    entropy_diphone : alpha * entropy_norm + (1 - alpha) * diphone_coverage_norm

    Both components are normalized to [0, 1] before combining, making alpha
    interpretable: 1.0 = pure entropy, 0.0 = pure diphone coverage.

    Args:
        alpha: Weight for entropy component (0-1). Only used in entropy_diphone mode.
    """
    total = np.sum(combined_vector)
    if total == 0:
        return 0.0

    probs = combined_vector / total
    probs_nonzero = probs[probs > 0]
    entropy_norm = float(-np.sum(probs_nonzero * np.log2(probs_nonzero))) / MAX_ENTROPY

    if method == "entropy":
        return entropy_norm

    # entropy_diphone
    diphone_norm = len(combined_diphones) / TOTAL_DIPHONES
    return alpha * entropy_norm + (1.0 - alpha) * diphone_norm


# ---------------------------------------------------------------------------
# Metrics (for evaluation only, not optimization)
# ---------------------------------------------------------------------------

def compute_entropy(combined: np.ndarray) -> float:
    total = np.sum(combined)
    if total == 0:
        return 0.0
    probs = combined / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_kl_divergence(combined: np.ndarray) -> float:
    total = np.sum(combined)
    if total == 0:
        return float("inf")
    epsilon = 1e-9
    session_probs = (combined / total) + epsilon
    session_probs /= session_probs.sum()
    ref = FRENCH_REF_PROBS + epsilon
    ref /= ref.sum()
    return float(np.sum(session_probs * np.log2(session_probs / ref)))


def compute_wasserstein(combined: np.ndarray) -> float:
    total = np.sum(combined)
    if total == 0:
        return float("inf")
    session_probs = combined / total
    positions = np.arange(len(FRENCH_REF), dtype=float)
    return float(wasserstein_distance(positions, positions, session_probs, FRENCH_REF_PROBS))


def compute_diphone_coverage(session: tuple, corpus: dict, categories: list) -> float:
    observed = set()
    for cat_idx, cat in enumerate(categories):
        observed.update(corpus[cat][session[cat_idx]]["diphones_set"])
    return round(len(observed) / TOTAL_DIPHONES * 100, 1)


# ---------------------------------------------------------------------------
# Optimization engine
# ---------------------------------------------------------------------------

def run_optimization(corpus: dict, method: str = "entropy_diphone", alpha: float = 0.5) -> tuple:
    """
    Globally optimal session assignment via exhaustive search over (4!)^4 = 331,776 candidates.
    Evaluates all 4 sessions simultaneously to avoid the myopia of greedy approaches.

    Args:
        method : 'entropy' or 'entropy_diphone'
        alpha  : entropy weight in [0, 1] — only used by entropy_diphone

    Returns:
        sessions   : list of 4 sessions, each a tuple of text_ids per category
        best_score : total score of the winning assignment
        tied_count : number of assignments tied at the best score
    """
    categories = list(corpus.keys())
    all_perms = {cat: list(permutations(corpus[cat].keys())) for cat in categories}

    best_total_score = -np.inf
    best_assignment  = None
    tied_count       = 0

    # Local cache to avoid repeated dict lookups in the hot loop
    cat_0, cat_1, cat_2, cat_3 = categories
    c0, c1, c2, c3 = corpus[cat_0], corpus[cat_1], corpus[cat_2], corpus[cat_3]

    for p0 in all_perms[cat_0]:
        for p1 in all_perms[cat_1]:
            for p2 in all_perms[cat_2]:
                for p3 in all_perms[cat_3]:
                    total_score = 0.0

                    for idx in range(4):
                        v0, d0 = c0[p0[idx]]["vector"], c0[p0[idx]]["diphones_set"]
                        v1, d1 = c1[p1[idx]]["vector"], c1[p1[idx]]["diphones_set"]
                        v2, d2 = c2[p2[idx]]["vector"], c2[p2[idx]]["diphones_set"]
                        v3, d3 = c3[p3[idx]]["vector"], c3[p3[idx]]["diphones_set"]
                        total_score += compute_score(v0+v1+v2+v3, d0|d1|d2|d3, method, alpha)

                    if total_score > best_total_score + 1e-9:
                        best_total_score = total_score
                        best_assignment  = (p0, p1, p2, p3)
                        tied_count       = 1
                    elif abs(total_score - best_total_score) <= 1e-9:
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
    categories = list(corpus.keys())
    coverages, coef_variations = [], []
    session_entropies, session_kl, session_wasserstein, session_diphone_cov = [], [], [], []
    under_represented_counts = 0

    for session in sessions:
        combined_counts = np.zeros(len(FRENCH_REF))
        for cat_idx, cat in enumerate(categories):
            combined_counts += corpus[cat][session[cat_idx]]["vector"]

        coverages.append(np.count_nonzero(combined_counts) / len(FRENCH_REF) * 100)

        mean_val = np.mean(combined_counts)
        coef_variations.append(np.std(combined_counts) / mean_val if mean_val > 0 else 0)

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

TIE_THRESHOLD = int(TOTAL_DIPHONES * 0.001)


def print_sessions(sessions: list, corpus: dict, label: str, metrics: dict, best_score: float, tied_count: int):
    categories = list(corpus.keys())

    print(f"\n  Sessions — {label}")
    print(f"  Total optimized score : {best_score:.6f}")
    print(f"  Ex-aequo assignments  : {tied_count:,} / 331,776")
    if tied_count > TIE_THRESHOLD:
        print(f"  *** WARNING: method is NOT discriminating ({tied_count:,} tied assignments)")
    print("  " + "-" * 70)
    print(f"  {'Session':<10} {'Entropy':>9} {'KL div':>8} {'Wasserstein':>13} {'Diphones':>10}")
    print("  " + "-" * 70)

    for i, session in enumerate(sessions):
        print(
            f"  Session {i+1}"
            f"   {metrics['session_entropies'][i]:>7.4f}"
            f"   {metrics['session_kl'][i]:>6.4f}"
            f"   {metrics['session_wasserstein'][i]:>11.4f}"
            f"   {str(metrics['session_diphone_cov'][i]) + '%':>9}"
        )
        for cat_idx, cat in enumerate(categories):
            print(f"    [{cat}] {session[cat_idx]}")

    print("  " + "-" * 70)


def print_comparison_table(results: list[dict]):
    """Print a side-by-side comparison table for all methods."""
    labels = [r["label"] for r in results]

    col_w = 16
    header = f"{'Metric':<35}"
    for label in labels:
        header += f" | {label:<{col_w}}"
    sep = "-" * (35 + (col_w + 3) * len(results))

    def row(name, values):
        line = f"{name:<35}"
        for v in values:
            line += f" | {str(v):<{col_w}}"
        return line

    print(f"\n{header}")
    print(sep)
    print(row("Worst-Case Phoneme Coverage",  [str(r['metrics']['min_coverage']) + '%'        for r in results]))
    print(row("Distribution Dispersion (CV)", [r['metrics']['avg_cv']                         for r in results]))
    print(row("Vulnerable Phones (< 3 occ.)", [r['metrics']['vulnerable_phonemes']             for r in results]))
    print(row("Avg KL Divergence vs French",  [round(float(np.mean(r['metrics']['session_kl'])), 4)           for r in results]))
    print(row("Avg Wasserstein vs French",    [round(float(np.mean(r['metrics']['session_wasserstein'])), 4)  for r in results]))
    print(row("Avg Diphone Coverage",         [str(round(float(np.mean(r['metrics']['session_diphone_cov'])), 1)) + '%' for r in results]))
    print(row("Ex-aequo Assignments",         [f"{r['tied']:,}/331,776"                        for r in results]))
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

ALPHA = 0.8  # Entropy weight for entropy_diphone (0 = diphones only, 1 = entropy only)

def main():
    print("=" * 75)
    print("Objective Pipeline Benchmarking Suite".center(75))
    print(f"Entropy+Diphone alpha = {ALPHA}  (1.0 = pure entropy, 0.0 = pure diphone)".center(75))
    print("=" * 75)

    corpus = load_corpus()

    # Run both methods
    methods = [
        {"key": "entropy",         "label": "Entropy",          "alpha": ALPHA},
        {"key": "entropy_diphone", "label": f"Entropy+Diphone (α={ALPHA})", "alpha": ALPHA},
    ]

    results = []
    for m in methods:
        print(f"\nRunning {m['label']}...")
        sessions, score, tied = run_optimization(corpus, method=m["key"], alpha=m["alpha"])
        metrics = evaluate_sessions(sessions, corpus)
        results.append({
            "label":    m["label"],
            "sessions": sessions,
            "score":    score,
            "tied":     tied,
            "metrics":  metrics,
        })

    # Comparison table
    print_comparison_table(results)

    # Per-session detail
    for r in results:
        print_sessions(r["sessions"], corpus, r["label"], r["metrics"], r["score"], r["tied"])

    # Verdict
    ent, edp = results[0], results[1]
    ent_kl  = float(np.mean(ent["metrics"]["session_kl"]))
    edp_kl  = float(np.mean(edp["metrics"]["session_kl"]))
    ent_dp  = float(np.mean(ent["metrics"]["session_diphone_cov"]))
    edp_dp  = float(np.mean(edp["metrics"]["session_diphone_cov"]))

    print("\n SCIENTIFIC VERDICT:")
    if edp_dp > ent_dp and edp_kl <= ent_kl + 0.002:
        print(f"ENTROPY+DIPHONE (α={ALPHA}) is superior.")
        print(f"  Diphone gain   : +{edp_dp - ent_dp:.1f}%")
        print(f"  KL cost        : +{edp_kl - ent_kl:.4f} bits (negligible)")
    elif edp_dp > ent_dp:
        print(f"ENTROPY+DIPHONE gains diphone coverage (+{edp_dp - ent_dp:.1f}%)")
        print(f"  but at a KL cost of +{edp_kl - ent_kl:.4f} bits vs pure entropy.")
        print(f"  Adjust ALPHA downward if diphone coverage is the priority.")
    else:
        print("Both methods produce equivalent sessions for this corpus.")
        print("Use ENTROPY — it is simpler and equally effective.")

    print("=" * 75)


if __name__ == "__main__":
    main()