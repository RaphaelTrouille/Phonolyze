# Phonolyze

Tools for building a phonologically balanced French reading corpus and optimizing recording sessions.

## Prerequisites

- Python 3.12+
- [espeak-ng](https://github.com/espeak-ng/espeak-ng) (required by `phonemizer`)

```bash
brew install espeak-ng   # macOS
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Workflow

1. **Build the registry** — phonemize all texts under `data/raw_texts/`:

   ```bash
   python scripts/build_registry.py
   ```

2. **Optimize sessions** — assign 16 texts to 4 recording sessions (global exhaustive search):

   ```bash
   python scripts/optimize_sessions.py
   ```

3. **Benchmark methods** — compare diversity vs entropy with full KPIs:

   ```bash
   python scripts/benchmark_methods.py
   ```

## Project layout

| Path | Purpose |
|------|---------|
| `corpus/` | Phoneme analysis and coverage utilities |
| `data/raw_texts/` | Source reading texts by category |
| `data/processed/corpus_registry.json` | Precomputed phoneme metadata |
| `scripts/` | Registry builder, optimizer, benchmark |
| `metadata/` | Pydantic schemas for speaker/utterance metadata |
