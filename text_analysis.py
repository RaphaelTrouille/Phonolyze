from collections import Counter
from phonemizer.separator import Separator
from phonemizer import phonemize
from num2words import num2words

def normalize_text(text: str) -> str:
    # Convert numbers to words
    words = []
    for word in text.split():
        if word.isdigit():
            words.append(num2words(int(word), lang='fr'))
        else:
            words.append(word)
    return " ".join(words)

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
                if p and p not in [' ', '', '.', ',', '!', '?', ';', ':']:
                    all_phonemes.append(p)
                
    return Counter(all_phonemes)
    
if __name__ == "__main__":
    phrases = [
        "oui ou non.",
        "90",
        "Le renard brun rapide saute par-dessus le chien paresseux.",
        "La pluie tombe doucement sur les toits de la ville.",
        "Le soleil se couche à l'horizon, peignant le ciel de couleurs vives."
    ]
    distribution = analyze_phoneme_distribution(phrases)
    print("Phonemes distribution: ")
    for phoneme, count in distribution.most_common():
        print(f"Phoneme: [{phoneme}] : {count} occurrences")