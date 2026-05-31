import re
from itertools import product
from collections import Counter
from phonemizer.separator import Separator
from phonemizer import phonemize
from num2words import num2words
try:
    from corpus.phoneme_coverage import FRENCH_REF
except ModuleNotFoundError:
    from phoneme_coverage import FRENCH_REF

def normalize_text(text: str) -> str:
    # Convert numbers to words

    if not text:
        return ""
    # Global regex search for raw sequences of digits (\d+)
    # This intercepts numbers even if attached to commas, periods, or other punctuation.
    text_expanded = re.sub(
        r'\d+', lambda match: num2words(int(match.group(0)), lang='fr'),
        text)
    # Standardize whitespace and handle casin lower bounds
    return text_expanded.lower().strip()

def analyze_phoneme_distribution(texts: list[str]) -> Counter:

    # 1. Normalization -> numbers to words
    normalized_texts = [normalize_text(t) for t in texts]
    
    # 2. Phonetization
    # strip=True removes spaces at the beginning and end of sentences.
    transcriptions = phonemize(
        normalized_texts,
        language='fr-fr',
        backend='espeak',
        preserve_punctuation=False,
        separator=Separator(phone='|'),
        strip=True
    )

    all_phonemes = []

    for sentence in transcriptions:
        # 2. Quick cleanup of the input texts to ignore spaces and punctuation
        words = sentence.split(' ')
        for w in words:           
            raw_phonemes = w.split('|')

            for p in raw_phonemes:
                p = p.strip()
                if p and p in FRENCH_REF:
                    all_phonemes.append(p)
                
    return Counter(all_phonemes)
    
def analyze_diphone_distribution(texts: list[str]) -> Counter:
    """
    Extract and count all diphones (consecutive phoneme pairs) from a list of texts.
 
    Diphones are extracted within each word only — no cross-word boundaries,
    since coarticulation effects at word boundaries are less consistent and
    harder to control in a recording corpus.
 
    Example: "chat" -> [ʃ, a] -> diphone (ʃ, a)
             "pas"  -> [p, a] -> diphone (p, a)
 
    Args:
        texts: Raw French text strings (numbers will be normalized).
 
    Returns:
        Counter mapping (phoneme_1, phoneme_2) tuples to their occurrence count.
    """
    # 1. Normalize
    normalized_texts = [normalize_text(t) for t in texts]
 
    # 2. Phonetize — same pipeline as analyze_phoneme_distribution
    transcriptions = phonemize(
        normalized_texts,
        language='fr-fr',
        backend='espeak',
        preserve_punctuation=False,
        separator=Separator(phone='|'),
        strip=True
    )
 
    diphones = []
    for sentence in transcriptions:
        words = sentence.split(' ')
        for word in words:
            raw_phonemes = word.split('|')
            # Clean phonemes — same filter as analyze_phoneme_distribution
            phonemes = [
                p.strip() for p in raw_phonemes
                if p.strip() and p.strip() in FRENCH_REF
            ]
            # Build diphones within the word only
            for i in range(len(phonemes) - 1):
                diphones.append((phonemes[i], phonemes[i + 1]))
 
    return Counter(diphones)
 
 
def diphone_coverage(texts: list[str], ref_phonemes: list[str]) -> dict:
    """
    Compute diphone coverage metrics against the theoretical space of all
    possible diphone pairs from a reference phoneme set.
 
    Args:
        texts:          Raw French text strings.
        ref_phonemes:   Reference phoneme list (e.g. FRENCH_REF).
 
    Returns:
        dict with:
            - total_possible   : number of possible diphones (len(ref)^2)
            - total_observed   : number of distinct diphones found in texts
            - coverage_pct     : observed / possible * 100
            - diphone_counts   : full Counter of observed diphones
            - missing          : set of (p1, p2) pairs present in ref but not in texts
    """
    
 
    diphone_counts = analyze_diphone_distribution(texts)
    observed = set(diphone_counts.keys())
 
    all_possible = set(product(ref_phonemes, repeat=2))
    total_possible = len(all_possible)
    total_observed = len(observed)
 
    return {
        "total_possible":  total_possible,
        "total_observed":  total_observed,
        "coverage_pct":    round(total_observed / total_possible * 100, 1),
        "diphone_counts":  diphone_counts,
        "missing":         all_possible - observed,
    }
 
 
# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
 
    phrases = [
        "Le chat mange une souris dans la montagne.",
        "Trois petits chats jouent sous la pluie."
    ]
 
    print("── Diphone distribution ──")
    diphone_dist = analyze_diphone_distribution(phrases)
    for diphone, count in diphone_dist.most_common(20):
        print(f"  [{diphone[0]}]-[{diphone[1]}] : {count}")
 
    print("\n── Diphone coverage vs FRENCH_REF ──")
    cov = diphone_coverage(phrases, FRENCH_REF)
    print(f"  Possible  : {cov['total_possible']}")
    print(f"  Observed  : {cov['total_observed']}")
    print(f"  Coverage  : {cov['coverage_pct']}%")
    print(f"\n  Missing diphones (first 20):")
    for d in sorted(cov['missing'])[:20]:
        print(f"    [{d[0]}]-[{d[1]}]")