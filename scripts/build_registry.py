"""
Compile corpus files dynamically into a single structured JSON registry, 
mapping categories from subfolder archiecture names.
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

def extract_phoneme_sequence(text: str) -> str:
    """
    Leverages exact phonemizer setup to convert a single text block
    into a continuous space-separated string of clean phonemes.
    """

    # 1. Generatephonemes using native parameters
    transcriptions = phonemize(
        [text],
        language='fr-fr',
        separator=Separator(phone='|', word=' '),
        backend='espeak',
        strip=True,
        preserve_punctuation=False,
        with_stress=False
    )[0] # Take the first entry since we pass a single-item list

    transcriptions = re.sub(r"\([a-z\-]+\)", "", transcriptions)

    # 2. Parsing logic to filter characters out
    clean_phonemes = []
    words = transcriptions.split(' ')
    for w in words:
        raw_phonemes = w.split('|')
        for p in raw_phonemes:
            p = p.strip()
            if p and p in FRENCH_REF:
                clean_phonemes.append(p)

    return " ".join(clean_phonemes)

def main():
    print("[*] Initializing automated directory registration pipeline...")

    if not RAW_DIR.exists():
        print(f"[!] Error: Raw directory '{RAW_DIR}' does not exist.")
        sys.exit(1)

    registry = {}
    counter = 1

    # Dynamically traverse all subdirectories and files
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
        
    # Write out output pipeline registry
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, 'w', encoding='utf-8') as json_file:
        json.dump(registry, json_file, ensure_ascii=False, indent=2)

        print(f"\n Build complete. System metadata logged directly to: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()