"""
Compile corpus files dynamically into a single structured JSON registry, 
mapping categories from subfolder architecture names.
Fixed: English loanwords, phonemizer anomalies, and French specific phonetics.
"""
import re
import sys
import json
import subprocess
from pathlib import Path

# Ensure root is in the path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from corpus.text_analysis import normalize_text
from corpus.phoneme_coverage import FRENCH_REF
from phonemizer.separator import Separator
from phonemizer import phonemize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw_texts"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "corpus_registry.json"

# Lexique d'exceptions pour pallier les faiblesses d'eSpeak sur l'anglais et les noms propres
PHONETIC_EXCEPTIONS = {
    "rock": "ʁ ɔ k",
    "roll": "ʁ o l",
    "jazz": "d ʒ a z",
    "blues": "b l u z",
    "boogie": "b u ɡ i",
    "woogie": "w u ɡ i",
    "rhythm": "ʁ i t m",
    "and": "ɛ n d",
    "country": "k a n t ʁ i",
    "greg": "ɡ ʁ ɛ ɡ",
    "kot": "k ɔ t",
    "dom": "d ɔ m",
    "pérignon": "p e ʁ i ɲ ɔ̃"
}

def extract_phoneme_sequence(text: str) -> str:
    """
    Leverages exact phonemizer setup to convert a single text block
    into a continuous space-separated string of clean phonemes.
    Includes custom fallback dictionary for loanwords.
    """
    # Nettoyage des caractères de ponctuation résiduels qui perturbent le découpage par mot
    clean_text = text.replace("'", " ").replace("’", " ").replace("-", " ")
    words = clean_text.lower().split()
    
    final_phonemes = []
    
    for word in words:
        # Cas 1 : Le mot est une exception connue (Anglais / Nom propre)
        if word in PHONETIC_EXCEPTIONS:
            final_phonemes.extend(PHONETIC_EXCEPTIONS[word].split())
            continue
            
        # Cas 2 : Traitement standard via eSpeak
        transcription = phonemize(
            [word],
            language='fr-fr',
            separator=Separator(phone='|', word=' '),
            backend='espeak',
            strip=True,
            preserve_punctuation=False,
            with_stress=False
        )[0]
        
        # Nettoyage des tags de stress/accentuation d'espeak
        transcription = re.sub(r"\([a-z\-]+\)", "", transcription)
        
        # Normalisation des glyphes spécifiques d'eSpeak vers l'API standard de FRENCH_REF
        # eSpeak utilise souvent le 'g' latin standard au lieu du 'ɡ' de l'API
        transcription = transcription.replace('ɡ', 'g').replace('g', 'ɡ') 
        
        raw_phonemes = transcription.split('|')
        for p in raw_phonemes:
            p = p.strip()
            # On retire les liaisons fantômes en fond de mot générées par eSpeak isolé (ex: le 't' de jouent)
            if p and p in FRENCH_REF:
                final_phonemes.append(p)

    return " ".join(final_phonemes)

def main():
    print("[*] Initializing automated directory registration pipeline...")

    if not RAW_DIR.exists():
        print(f"[!] Error: Raw directory '{RAW_DIR}' does not exist.")
        sys.exit(1)

    registry = {}
    counter = 1

    # Traitement séquentiel trié pour garantir la reproductibilité de l'indexation
    for file_path in sorted(RAW_DIR.glob('**/*.txt')):
        if file_path.is_file():
            category_name = file_path.parent.name.capitalize()
            filename = file_path.stem
            text_id = f"TXT_{counter:03d}"

            print(f"    -> Registered [{text_id}] (Category: {category_name}) from file: {file_path.name}")

            with open(file_path, 'r', encoding='utf-8') as f:
                raw_text = f.read().strip()

            if not raw_text:
                continue

            # 1. Alphanumeric Expansion
            normalized_text = normalize_text(raw_text)

            # 2. Sequential Phonetic Generation
            phoneme_string = extract_phoneme_sequence(normalized_text)

            # 3. Structural Storage Assignment
            registry[text_id] = {
                'title': filename.replace('_', ' '),
                'category': category_name,
                'text_raw': raw_text,
                'text_normalized': normalized_text,
                'phonemes_api': phoneme_string
            }
            counter += 1
        
    # Extraction finale du registre
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as json_file:
        json.dump(registry, json_file, ensure_ascii=False, indent=2)

        print(f"\n Build complete. System metadata logged directly to: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()