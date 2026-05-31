"""
Phonolyze Session Optimizer
Groups 16 texts into 4 balanced sessions (1 text per category per session)
using the same global exhaustive optimizer as benchmark_methods.py.
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(str(Path(__file__).resolve().parents[1]))

from corpus.phoneme_coverage import FRENCH_REF
from scripts.benchmark_methods import load_corpus, run_optimization, get_vector

# Options:
#  - "entropy"   : Maximizes Shannon Entropy (balances relative frequencies) — recommended
#  - "diversity" : Maximizes unique phoneme counts (non-discriminating when texts already cover the inventory)
OPTIMIZATION_METHOD = "entropy"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_registry.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "session_optimization"
TIE_THRESHOLD = int(331_776 * 0.001)


def plot_comparative_sessions(session_counts: dict):
    """Generates and saves a grouped bar chart comparing phoneme counts across all 4 sessions."""
    sns.set_theme(style="whitegrid")

    x = np.arange(len(FRENCH_REF))
    width = 0.2

    fig, ax = plt.subplots(figsize=(16, 8))

    colors = ['#3498db', '#2ecc71', '#f1c40f', '#e74c3c']
    for idx, (session_label, counts) in enumerate(session_counts.items()):
        ax.bar(x + (idx * width) - (1.5 * width), counts, width, label=session_label, color=colors[idx], edgecolor='black', alpha=0.85)

    ax.set_title("Phoneme Distribution Balance Across Optimized Recording Sessions", fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel("Phonemes (IPA Reference Set)", fontsize=12, labelpad=10)
    ax.set_ylabel("Absolute Phoneme Occurrences", fontsize=12, labelpad=10)
    ax.set_xticks(x)
    ax.set_xticklabels(FRENCH_REF, fontsize=11, fontweight='semibold')
    ax.legend(fontsize=12, loc='upper right')

    plt.tight_layout()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    chart_path = OUTPUT_DIR / f"session_comparison_balance_{OPTIMIZATION_METHOD}.png"
    plt.savefig(chart_path, dpi=300)
    print(f"Comparative visualization plot saved to: {chart_path.relative_to(PROJECT_ROOT)}")


def main():
    print("=" * 60)
    print("Phonolyze Session Balancer (Registry-Based)".center(60))
    print("=" * 60)

    if not REGISTRY_PATH.exists():
        print(f"Error: Registry file missing at {REGISTRY_PATH}")
        print("Please run 'python scripts/build_registry.py' first to generate it.")
        sys.exit(1)

    print("[*] Loading text metadata from corpus_registry.json...")
    corpus = load_corpus()
    categories = list(corpus.keys())
    print(f"[*] Detected categories in registry: {categories}.")

    print(f"[*] Running global exhaustive optimization ({OPTIMIZATION_METHOD})...")
    best_sessions, best_score, tied_count = run_optimization(corpus, method=OPTIMIZATION_METHOD)

    if OPTIMIZATION_METHOD == "diversity" and tied_count > TIE_THRESHOLD:
        print(f"\n*** WARNING: {tied_count:,} assignments share the best diversity score.")
        print("*** Diversity mode is not discriminating — prefer entropy mode.\n")

    print(f"\n{'=' * 20}{OPTIMIZATION_METHOD} Optimized Recording Sessions{'=' * 20}")
    session_plot_data = {}
    total_ref_len = len(FRENCH_REF)

    for idx, session in enumerate(best_sessions, 1):
        combined_counts = np.zeros(total_ref_len)
        for i, cat in enumerate(categories):
            combined_counts += get_vector(corpus, cat, session[i])

        session_label = f"Session {idx}"
        session_plot_data[session_label] = combined_counts

        unique_covered = np.count_nonzero(combined_counts)
        coverage_pct = (unique_covered / total_ref_len) * 100
        total_phonemes = int(np.sum(combined_counts))

        print(f"\n [{session_label}]")
        print(f"   ├─ Composition   : {', '.join(session)}")
        print(f"   ├─ Total Phones  : {total_phonemes} instances read")
        print(f"   ├─ Unique Phones : {unique_covered} / {total_ref_len} symbols")
        print(f"   └─ Batch Coverage: {coverage_pct:.2f}% of French Reference Set")

        missing = [FRENCH_REF[i] for i, count in enumerate(combined_counts) if count == 0]
        if missing:
            print(f"    Unobserved in this session block: {missing}")
        else:
            print("     Perfect standalone coverage block!")

    print(f"\n   Total optimized score : {best_score:.4f}")
    print(f"   Ex-aequo assignments  : {tied_count:,} / 331,776")
    print("\n" + "=" * 65 + "\n")

    print("[*] Launching visualization engine...")
    plot_comparative_sessions(session_plot_data)
    print("[+] Optimization and evaluation workflow finished successfully.\n")


if __name__ == "__main__":
    main()
