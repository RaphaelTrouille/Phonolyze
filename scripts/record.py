
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          SPEECH TRACKING EEG — Stimulus Recording Pipeline                   ║
║          Recording script audio with CLI with Pydantic validation            ║
╚══════════════════════════════════════════════════════════════════════════════╝
 
Dependancies :
    pip install sounddevice soundfile pydantic numpy
 
Usage :
    python record_stimulus.py
 
Key Features :
  • Automatic incrementation of speaker_id by scanning data/metadata/
  • Automatic session assignment by balancing slots :
      Each session = 4 slots : H-natif, H-accent, F-natif, F-accent
      → The session with the available slot corresponding to the speaker's profile
        is automatically assigned (priority to the smallest session).
  • Compatibility with macOS M4 (Apple Silicon) via sounddevice/PortAudio
 
Architecture de sortie (BIDS-inspired) :
    data/
    ├── audio/
    │   └── sub-SPK001_ses-01_accent-yes_TXT01.wav
    └── metadata/
        └── sub-SPK001_ses-01_accent-yes_TXT01.json
"""

import json
import logging
import re
import sys
import threading
import time
import textwrap
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import sounddevice as sd
import soundfile as sf
from pydantic import BaseModel, Field,field_validator

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# ┌───────────────────────────────────────────────────────────────────────────┐
# │  MAPPING SESSION → TEXTS  ← ONLY THING TO MODIFY BETWEEN STUDIES          │
# │  Key : Session ID (int)                                                   │
# │  Values : sorted list of text_ids as they appear in corpus_registry.json. │
# │            (ex: "TXT_001")                                                │
# └───────────────────────────────────────────────────────────────────────────┘
SESSION_MAPPING: dict[int, list[str]] = {
    1: ["TXT_001", "TXT_007", "TXT_010", "TXT_015"],
    2: ["TXT_002", "TXT_005", "TXT_009", "TXT_014"],
    3: ["TXT_003", "TXT_006", "TXT_012", "TXT_016"],
    4: ["TXT_004", "TXT_008", "TXT_011", "TXT_013"]
}
# JSON with processed data (run build_registry.py if failure to compile)
CORPUS_REGISTRY_PATH = Path("data/processed/corpus_registry.json")

# ACCENT DETECTION: only metropolitan France = no accent in this study
NATIVE_FRENCH_LABELS: set[str] = {"français", "francais", "fr", "french"}
NATIVE_FRENCH_REGIONS: set[str] = {"france", "fr"}

# AUDIO PARAMETERS
SAMPLE_RATE: int = 44100
CHANNELS: int = 1
BIT_DEPTH: int = 16
SUBTYPE: str = 'PCM_16'

# RMS MONITORING
RMS_SILENCE_THRESHOLD: float = 50.0 # below = mic likely muted
RMS_CLIP_THRESHOLD: float = 28000.0 # above = mic likely clipping (int16 max: 32767)
RMS_MONITOR_DURATION: float = 2.0   # duration of level check



class SpeakerSchema(BaseModel):
    """Blueprint for speaker sociolinguistic metadata."""
    speaker_id: str           = Field(..., description="Unique ID, format: SPK_XXX")
    age: int                  = Field(..., ge=18, le=100, description="Age must be between 18 and 100")
    gender: Literal["M", "F"] = Field(..., description="Gender identity: M, F")
    native_language: str      = Field(..., description="Speaker's first language (L1)")
    region: str               = Field(..., description="Geographical region of native speaking")
    french_level: Literal["A1", "A2", "B1", "B2", "C1", "C2", "native"] = Field(
        ..., description="CEFR level of French proficiency")
    experience: float         = Field(
        ..., ge=0, description="Years of experience speaking French (e.g. studies, living in french speaker country...)")

    @field_validator('speaker_id')
    @classmethod
    def validate_id_format(cls, v: str) -> str:
        """Ensures speaker_id follows the format SPK_XXX where XXX is a three-digit number."""
        if not re.match(r'^SPK_\d{3}$', v):
            raise ValueError("speaker_id must be in the format 'SPK_XXX' where XXX is a three-digit number.")
        return v


class UtteranceSchema(BaseModel):
    """Blueprint for recorded audio session metadata (supporting long text readings)."""
    utterance_id: str = Field(..., description="Unique track ID, format: SPK_XXX_TXT_YY")
    speaker_id: str = Field(..., description="Associated speaker ID")
    text_id: str = Field(..., description="ID of the text read, format: TXT_YY")
    text_raw: str = Field(..., description="The complete original text read by the speaker")
    text_normalized: str = Field(..., description="Cleaned text with expanded numbers and acronyms")
    duration_seconds: float = Field(..., ge=0, description="Total audio duration of the recording")
    is_segmented: bool = Field(default=False, description="True if the recording is segmented into smaller parts")

    # Additional fields generated during processing
    accent: Literal["yes", "no"] = Field(..., description="Presence of non-native accent")
    gender: Literal["M", "F"] = Field(..., description="Speaker gender, copied from SpeakerSchema")
    session_id: str = Field(..., description="Session ID, format: ses-XX")
    recording_timestamp: str = Field(..., description="ISO 8601 timestamp of recording")
    sample_rate: int = Field(default=44100, description="Sampling frequency")
    bit_depth: int = Field(default=16, description="PCM bit depth")
    channels: int = Field(default=1, description="Number of audio channels (1 for mono, 2 for stereo)")
    filename: str = Field(..., description="BIDS-inspired filename without extension")


# ---------------------------------------------------------------------------
# Loading corpus registry
# ---------------------------------------------------------------------------

def load_corpus(registry_path: Path = CORPUS_REGISTRY_PATH) -> dict:
    """
    Load JSON registry of texts.
 
    Expected JSON format:
        {
          "TXT_001": {
            "title": "...",
            "category": "...",
            "text_raw": "...",
            "text_normalized": "...",
            "phonemes_api": "..."   ← ignoré, non utilisé dans le script
          },
          ...
        }
 
    Returns:
        dict[text_id, entry] — Complete registry indexed by text_id.
 
    Raises:
        SystemExit if file is missing or invalid.
    """
    if not registry_path.exists():
        print(f"Error: Corpus registry file not found at {registry_path}")
        print(" [Info:]  Verify that 'python scripts/build_registry.py' has been run successfully to generate the registry.\n",
            "Location of the registry file can be modified in the 'CORPUS_REGISTRY_PATH' variable at the top of this script.")
        sys.exit(1)

    try:
        with open(registry_path, 'r', encoding='utf-8') as f:
            registry = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in corpus registry file at {registry_path}")
        print(f" [Info:]  Error details: {e}")
        sys.exit(1)

    return registry

def build_sessions_texts(
        corpus: dict[str, dict],
        session_mapping: dict[int, list[str]] = SESSION_MAPPING
) -> dict[int, list[dict]]:
    """
    Builds SESSION_TEXTS from the loaded corpus and session mapping.
 
    SESSION_TEXTS[session_num] = [
        {"id": "TXT_001", "raw": "...", "normalized": "...", "title": "..."},
        ...
    ]
 
    Validates that:
      - each text_id in the mapping exists in the corpus
      - each session contains exactly 4 texts
      - no text_id is used in multiple sessions
 
    Raises:
        SystemExit if an inconsistency is detected.
    """
    errors: list[str] = []
    all_ids: list[str] = []

    for ses_num, text_ids in session_mapping.items():
        if len(text_ids) != 4:
            errors.append(f"Session {ses_num} has {len(text_ids)} texts (expected 4).")
            
            for tid in text_ids:
                if tid not in corpus:
                    errors.append(f"    -Session {ses_num} contains unknown text_id: {tid}")
                
                all_ids.append(tid)

    # Check for duplicate across sessions
    seen: set[str] = set()
    for tid in all_ids:
        if tid in seen:
            errors.append(f"Duplicate text_id across sessions: {tid}")
        seen.add(tid)

    if errors:
        print("\n   Errors detected in session mapping:")
        for err in errors:
            print(f"    - {err}")
        sys.exit(1)

    results: dict[int, list[dict]] = {}
    for ses_num, text_ids in session_mapping.items():
        results[ses_num] = []
        for tid in text_ids:
            entry = corpus[tid]
            results[ses_num].append({
                "id":         tid,
                "raw":        entry["text_raw"],
                "normalized": entry["text_normalized"],
                "title":      entry["title"]
            })

    return results


# ---------------------------------------------------------------------------
# LOGGING SETUP
# ---------------------------------------------------------------------------
def setup_logger(log_dir: Path) -> logging.Logger:
    """
    Configure a persistent logger writing to data/logs/recording.log.
    Each run appends to the same file; timestamps identify sessions.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / 'recording.log'

    logger = logging.getLogger("stimulus_recorder")
    logger.setLevel(logging.DEBUG)

    # File handler: full detail
    fh = logging.FileHandler(log_path, encoding='utf-8')
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    ))

    # Avoid duplicate handlers if main() is called multiple times in tests
    if not logger.handlers:
        logger.addHandler(fh)

    return logger

# Global logger - initialised in main() once log dir is known
log: logging.Logger = logging.getLogger("stimulus_recorder")
# ---------------------------------------------------------------------------
# CLI utils
# ---------------------------------------------------------------------------

def banner():
    print("\n" + "=" * 70)
    print("    Phonolyze Stimulus Recording Pipeline".center(70))
    print("... Format : WAV PCM 16-bit | 44.1 kHz| Mono".center(70))
    print("=" * 70 + '\n')

def section(title: str) -> None:
    print(f"\n{'-' * 58}")
    print(f"  >> {title}")
    print(f"{'-' * 58}\n")

def ask(prompt: str, default: Optional[str] = None) -> str:
    suffix = f" [{default}]" if default is not None else ""
    while True:
        value = input(f"  {prompt}{suffix} : ").strip()
        if value:
            return value
        if default is not None:
            return default
        print(f"    [!] Required field")
        

def ask_choice(prompt: str, choices: list[str]) -> str:
    choices_str = " / ".join(choices)
    while True:
        value = input(f"  {prompt} ({choices_str}) : ").strip().upper()
        if value in [c.upper() for c in choices]:
            # Return the original case choice
            for c in choices:
                if c.upper() == value:
                    return c
        print(f"    [!] Invalid choice. Pick from: {choices_str}")


def ask_int(prompt: str, min_val: int, max_val: int) -> int:
    while True:
        raw = input(f"  {prompt} ({min_val} - {max_val}) : ").strip()
        try:
            value = int(raw)
            if min_val <= value <= max_val:
                return value
            print(f"  [!] Must be between {min_val} and {max_val}.")
        except ValueError:
            print(f"    [!] Integer required.")


def ask_float(prompt: str, min_val: float = 0.0, max_val=100) -> float:
    while True:
        raw = input(f"  {prompt} (number >= {min_val}) : ")
        try:
            value = float(raw)
            if max_val >= value >= min_val:
                return value
            print(f"    [!] Must be >= {min_val} and <= to your age")
            
        except ValueError:
            print(f"    [!] Decimal number required (e.g. 2.5).")
                
def wait_for_enter(message:str = "Press Enter to continue...") -> None:
    input(f"\n  >>  {message}")

# ---------------------------------------------------------------------------
# ACCENT DETECTION (Unicode normalized)
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    """
    Lowercase + strip + NFD Unicode normalization + remove diacritics.
    'Français' -> 'francais', 'França' -> 'franca', 'FRANCE ' -> 'france'
    """
    nfd = unicodedata.normalize("NFD", s.lower().strip())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")

def detect_accent(native_language: str, region: str) -> Literal["yes", "no"]:
    """
    Returns 'no' if L1 is French AND region is metropolitan France.
    All other cases (Belgian, Swiss, Quebecois...) -> accent = 'yes'
    Unicode-normalized: robust to 'Français', 'FRANCE', 'França', etc.
    """
    lang_native   = _normalize(native_language) in NATIVE_FRENCH_LABELS
    region_native = _normalize(region) in NATIVE_FRENCH_REGIONS
    return "no" if (lang_native and region_native) else "yes"


# ---------------------------------------------------------------------------
# SPEAKER REGISTRY
# ---------------------------------------------------------------------------

SPEAKER_REGISTRY_PATH = Path("data/metadata/speaker_registry.json")

def load_speaker_registry(path: Path = SPEAKER_REGISTRY_PATH) -> dict[str, dict]:
    """Load the central speaker registry. Returns empty dict if not yet created."""
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        log.warning(f"Could not read speaker registry at path {path}, starting fresh.")


def save_speaker_registry(
        speaker: SpeakerSchema,
        accent: str,
        session_number: int,
        registry: dict[str, dict],
        path: Path = SPEAKER_REGISTRY_PATH,
) -> None:
    """
    Upsert a speaker entry in the central registry and write to disk.
    Stored once per speaker, not duplicated across utterance JSONs.
    """
    registry[speaker.speaker_id] = {
        "speaker_id":      speaker.speaker_id,
        "age":             speaker.age,
        "gender":          speaker.gender,
        "native_language": speaker.native_language,
        "region":          speaker.region,
        "french_level":    speaker.french_level,
        "experience":      speaker.experience,
        "accent":          accent,
        "session_id":      f"ses-{session_number:02d}",
        "registered_at":   datetime.now().isoformat(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path,"w", encoding='utf-8') as f:
        json.dump(registry, f, ensure_ascii=False, indent=2)
    log.info(f"Speaker registry updated: {speaker.speaker_id}")


# ---------------------------------------------------------------------------
# AUTO-INCREMENTATION OF SPEAKER IDS
# ---------------------------------------------------------------------------
def scan_existing_speakers(metadata_dir: Path) -> list[int]:
    """Scan metadata JSONs and return all existing speaker numbers."""
    numbers: list[int] = []
    if not metadata_dir.exists():
        return numbers
    for json_file in metadata_dir.glob("*.json"):
        if json_file.name == "speaker_registry.json":
            # Also scan the registry for completeness
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    registry = json.load(f)
                for spk_id in registry:
                    m = re.match(r"^SPK_(\d{3})$", spk_id)
                    if m:
                        numbers.append(int(m.group(1)))
            except (json.JSONDecodeError, OSError):
                pass
            continue
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            m = re.match(r"^SPK_(\d{3})$", data.get("speaker_id", ""))
            if m:
                numbers.append(int(m.group(1)))
        except (json.JSONDecodeError, KeyError, OSError):
            continue
    return numbers

def next_speaker_id(metadata_dir: Path) -> str:
    """Determines the next available speaker ID based on existing metadata."""
    existing = scan_existing_speakers(metadata_dir)
    next_num = max(existing) + 1 if existing else 1
    return f"SPK_{next_num:03d}"

# ---------------------------------------------------------------------------
# AUTOMATIC SESSION ASSIGNMENT (slot balancing)
# ---------------------------------------------------------------------------
#
# Slots per session (4 slots):
#   Each session can accommodate 4 speakers with the following profiles:
#   (M, no)  M-native    (M, yes)  M-accent
#   (F, no)  F-native    (F, yes)  F-accent

#
# For a new speaker (gender + accent), we look for
# the first session (1->4) that has an available slot matching their profile.
# A slot is considered "taken" if exists a JSON with:
#   gender == speaker.gender AND accent == speaker.accent
#   AND session_id == "ses-XX"
# If all sessions are full for that profile, we assign to the session with the least total

SLOT_KEYS = [
    ("M", "no"),   # H-natif
    ("M", "yes"),  # H-accent
    ("F", "no"),   # F-natif
    ("F", "yes")   # F-accent
]

def build_session_matrix(metadata_dir: Path) -> dict[int, dict[tuple[str, str], int]]:
    """ Builds a session matrix counting the number of speakers per profile in each session.
    
    Returns:
        session_matrix[session_num][(gender, accent)] = [speaker_id, ...]

    Exemple:
        {
            1: { ("M", "no"): ["SPK_001"], ("M", "yes"): [], ("F", "no"): ["SPK_002"], ("F", "yes"): [] },
            2: { ("M", "no"): [], ("M", "yes"): ["SPK_003"], ("F", "no"): [], ("F", "yes"): ["SPK_004"] },
            ...
        }
    """

    # Initialize every session and profile as empty
    matrix: dict[int, dict[tuple[str, str], list[str]]] = {
        ses: {slot: [] for slot in SLOT_KEYS}
        for ses in range(1,5)
    }

    if not metadata_dir.exists():
        return matrix

    for json_file in metadata_dir.glob("*.json"):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

                # Extract relevant fields
                spk_id  = data.get("speaker_id", "")
                ses_raw = data.get("session_id", "")
                accent  = data.get("accent", "")
                gender  = data.get("gender", "")

                ses_match = re.match(r"^ses-(\d{2})$", ses_raw)
                if not ses_match:
                    print(f"Warning: Invalid session_id format in {json_file}: {ses_raw}")
                    continue
                ses_num = int(ses_match.group(1))
                if not ses_num in range(1, 5):
                    continue

                slot = (gender, accent)
                if slot in matrix[ses_num] and spk_id not in matrix[ses_num][slot]:
                    matrix[ses_num][slot].append(spk_id)
        except (json.JSONDecodeError, KeyError):
            print(f"Warning: Skipping invalid JSON file: {json_file}")
            continue

    return matrix

def assign_session(
    gender: str,
    accent: str,
    metadata_dir: Path,
) -> tuple[int, dict[int, tuple[str, str], list[str]]]:
    """
    Assign a session using strict round-robin per slot.
 
    Algorithm:
        Find the session with the fewest speakers for (gender, accent).
        On ties, pick the lowest session number.
 
    This guarantees cross-session balance regardless of how many total
    speakers are recorded:
        counts [1,0,0,0] -> assign ses-2
        counts [1,1,0,0] -> assign ses-3
        counts [1,1,1,1] -> assign ses-1  (full round complete, restart)
        counts [2,1,1,1] -> assign ses-2  (continues)
 
    Never raises: there is always a valid session to assign.
    """

    matrix    = build_session_matrix(metadata_dir)
    slot      = (gender, accent)
    counts    = {ses: len(matrix[ses][slot]) for ses in range(1, 5)}
    min_count = min(counts.values())
    for ses_num in range(1, 5): 
        if counts[ses_num] == min_count:
            return ses_num, matrix
    return 1, matrix    # unreachable


def display_session_dashboard(session_matrix: dict[int, dict[tuple[str, str], list[str]]],
                              assigned_session: int,
                              current_gender: str,
                              current_accent: str,
                              ) -> None:
    """
    Displays a dashboard  of session occupancy and highlights the assigned session for the new speaker.
    
    Exemple:
    ┌─────────────┬──────────┬──────────┬──────────┬──────────┐
    │             │  H-natif │ H-accent │  F-natif │ F-accent │
    ├─────────────┼──────────┼──────────┼──────────┼──────────┤
    │  Session 1  │ SPK_001  │    —     │ SPK_003  │    —     │  ← ASSIGNÉE
    │  Session 2  │    —     │    —     │    —     │    —     │
    ...
    """
    slot_labels = {
        ("M", "no"): "H-natif",
        ("M", "yes"): "H-accent",
        ("F", "no"): "F-natif",
        ("F", "yes"): "F-accent"
    }

    current_slot = (current_gender, current_accent)

    col_w = 10
    header_cols = "  ".join(f"{slot_labels[s]:^{col_w}}" for s in SLOT_KEYS)
    print(f"\n  {chr(39)*13}  {header_cols}")
    print(f"  {'-'*13}  {'  '.join(['-'*col_w]*4)}")

    for ses_num in range(1, 5):
        row_parts = []
        for slot in SLOT_KEYS:
            occupants = session_matrix[ses_num][slot]
            count = len(occupants)
            # Show count + last speaker ID (truncated), or '-' if empty
            last  = occupants[-1].replace("SPK_", "") if occupants else ""
            cell  = f"{count}({last})" if occupants else '-'
            
            # highlight current assigned session and slot
            if ses_num == assigned_session and slot == current_slot:
                cell = f"[{cell}]"
            row_parts.append(f"{cell:^{col_w}}")

        marker = "<< ASSIGNED" if ses_num == assigned_session else ""
        print(f"  Session {ses_num}     {'  '.join(row_parts)}{marker}")
    print()

# ---------------------------------------------------------------------------
# COLLECTING SPEAKER METADATA
# ---------------------------------------------------------------------------
def ask_from_registry(
    registry: dict[str, dict],
    field: str,
    prompt: str,
) -> str:
    """
    Display unique values already present in speaker_registry.json.

    Example
    -------
    [1] France
    [2] Belgium
    [3] Armenia
    [0] Other
    """

    values = sorted({
        entry[field].strip()
        for entry in registry.values()
        if entry.get(field)
    })

    while True:
        print(f"\n{prompt}")
        for i, value in enumerate(values, start=1):
            print(f"  [{i}] {value}")
        print("  [0] Other")

        choice = input("\nChoice : ").strip()

        if choice == "0":
            return input(f"Enter new {field}: ").strip()

        try:
            idx = int(choice)
            if 1 <= idx <= len(values):
                return values[idx - 1]
        except ValueError:
            pass

        print("Invalid choice.")

def collect_speaker_profile(metadata_dir: Path, speaker_registry: dict[str, dict]) -> SpeakerSchema:
    """Collects speaker metadata via CLI and validates with Pydantic."""

    section("Speaker Profile Information")

    # Compute next speaker ID
    suggested_id = next_speaker_id(metadata_dir)
    print(f"    Next available speaker ID: {suggested_id}\n")
    print(f"    Please enter the speaker's sociolinguistic informations.\n")

    while True:
        try:
            speaker_id = ask("Speaker ID (format SPK_XXX)", default=suggested_id)
            age = ask_int("Age", min_val=18, max_val=100)
            gender = ask_choice("Gender", ["M", "F"])
            native_language = ask_from_registry(speaker_registry, "native_language", "Mother tongue")
            region = ask_from_registry(speaker_registry, "region", "Country")
            french_level = ask_choice(
                "CEFR level of French proficiency", ["A1", "A2", "B1", "B2", "C1", "C2", "native"]
                )
            experience = ask_float(
                "Years of exposure to french language (ex: études, vie dans un pays francophone...)", min_val=0, max_val=age
                                    )
            speaker = SpeakerSchema(
                speaker_id=speaker_id,
                age=age,
                gender=gender,
                native_language=native_language,
                region=region,
                french_level=french_level,
                experience=experience,
            )

            # Profile verification
            accent = detect_accent(speaker.native_language, speaker.region)
            print(f"\n Profil validé :")
            print(f"    - ID.         : {speaker.speaker_id}")
            print(f"    - Age         : {speaker.age}")
            print(f"    - Gender      : {speaker.gender}")
            print(f"    - L1          : {speaker.native_language} ({speaker.region})")
            print(f"    - French      : {speaker.french_level} - {speaker.experience} ans d'expérience.")
            print(f"      Accent      : {'YES (non-natif)' if accent == 'yes' else 'NO (natif)'}")

            if ask("Confirm profile ? (y/n)", default="y").lower() in ("o", "oui", "y", "yes"):
                log.info(
                    f"Speaker profile collected: {speaker.speaker_id} | "
                    f"gender={speaker.gender} accent={accent} L1={speaker.native_language}"
                )
                return speaker
            print("\n Re-entering profile...\n")
            
        except Exception as e:
            log.warning(f"Profile validation error: {e}")
            print(f"\n [X] Validation error : {e}")

# ---------------------------------------------------------------------------
# ASSIGN SESSION TO SPEAKER & DISPLAY DASHBOARD
# ---------------------------------------------------------------------------

def select_sesion(speaker: SpeakerSchema, accent: str, metadata_dir: Path) -> int:
    """Auto-assign session, show dashboard, allow manual override."""
    section("Session Assignment")
    
    
    assigned, matrix = assign_session(speaker.gender, accent, metadata_dir)

    slot_label = {
        ("M", "no"): "Homme natif",
        ("M", "yes"): "Homme avec accent",
        ("F", "no"):  "Femme native",
        ("F", "yes"): "Femme avec accent",
    }[(speaker.gender, accent)]
    

    print(f"  Profil detected   : {slot_label}")
    print(f"  Assigned session  : Session {assigned}")
    print("\n  Current session occupancy:")
    display_session_dashboard(matrix, assigned, speaker.gender, accent)

    # Possibly manual override
    override = ask(
        f"Confirm Session {assigned} or enter another number (1-4)",
        default=str(assigned),
    )
    try:
        n = int(override)
        if 1 <= n <= 4:
            if n != assigned:
                log.warning(f"Session manually overriden: {assigned}->: {n}")
                print(f"    [!] Manually overriden to Session {n}")
            return n
    except ValueError:
        pass
    return assigned

# ---------------------------------------------------------------------------
# SESSION RESUME
# ---------------------------------------------------------------------------

def find_completed_texts(
        speaker: SpeakerSchema,
        session_number: int,
        accent: str,
        audio_dir: Path,
) -> set[str]:
    """
    Scan audio_dir for WAV files alreafy saved for this speaker+session.
    Returns the set of text_ids alredy recorded (e.g. {'TXT_001', 'TXT_005'})
    
    This allows resuming a session after a crash for interruption without
    re-recording texts that were already validated and saved.
    """
    completed: set[str] = set()
    spk_num = speaker.speaker_id.replace("SPK_", "")
    pattern = f"sub-SPK{spk_num}_ses-{session_number:02d}_accent-{accent}_TXT*.wav"

    for wav_file in audio_dir.glob(pattern):
        # Extract TXT_XXX from filename
        m = re.search(r"_TXT(\d+)\.wav$", wav_file.name)
        if m:
            completed.add(f"TXT_{m.group(1)}")
    return completed

# ---------------------------------------------------------------------------
# BIDS FILENAME & OUTPUT DIRS
# ---------------------------------------------------------------------------

def build_filename(speaker: SpeakerSchema, session_id: int, text_id: str, accent: str) -> str:
    """
    Generate filename BIDS-inspired without extension
    Format: sub-SPKxxx-ses-XX_accent-yes/no_TXTyy
    """
    spk_num = speaker.speaker_id.replace("SPK_", "")
    txt_num = text_id.replace("TXT_", "")
    return f"sub-SPK{spk_num}_ses-{session_id:02d}_accent-{accent}_TXT{txt_num}"

def ensure_output_dirs(base: Path = Path("data")) -> tuple[Path, Path, Path]:
    """
    Create organizational tree if not existing
    
    Returns: (audio_dir, metadata_dir)
    """
    audio_dir     = base / "audio"
    metadata_dir  = base / "metadata"
    log_dir       = base / "logs"
    for d in (audio_dir, metadata_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    return audio_dir, metadata_dir, log_dir

# -----------------------------------------------------------------------
# ASYNCHRONOUS AUDIO RECORDING
# -----------------------------------------------------------------------

def monitor_input_level(duration: float = RMS_MONITOR_DURATION) -> float: 
    """
    Record a short audio snippet and return the RMS amplitude.
    Used to detect muted or clipping microphones before a real take.
    """
    samples = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
    )
    sd.wait()
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))

def check_input_level(text_id: str) -> bool:
    """
    Run a 2-second RMS check and display a visual level bar.
    Warns if the level is too low (muted) or too high (clipping).
    Returns True if the level is acceptable, False otherwise.
    Experimenter can override and proceed regardless.
    """
    print(f"\n. Checking microphone level for {text_id}...")
    print("    Speak at normal volume for 2 seconds.")
    wait_for_enter("Press ENTER to start level check...")

    #rms = monitor_input_level(RMS_MONITOR_DURATION)

    duration: float = RMS_MONITOR_DURATION
    chunk_size: int = 1024
    max_rms_val: float = 32767.0

    peak_rms: float = 0.0
    start_time = time.time()
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16') as stream:
        while time.time() - start_time < duration:
            data_chunk, overflowed = stream.read(chunk_size)
            if overflowed:
                log.warning("Audio input overflow during level check")
            if len(data_chunk) > 0:
                current_rms = float(np.sqrt(np.mean(data_chunk.astype(np.float64) ** 2)))
                if current_rms > peak_rms:
                    peak_rms = current_rms
                
                bar_len  = int(min((current_rms / max_rms_val) * 40, 40))
                bar      = "#" * bar_len + "-" * (40- bar_len)
                pct      = (current_rms / max_rms_val) * 100
                print(f"\r  Level: [{bar}] {pct:5.1f}%  (RMS={current_rms:5.0f})", end="", flush=True)
            time.sleep(0.01)
    

    if peak_rms < RMS_SILENCE_THRESHOLD:
        print("  [!] WARNING: Level too low -- microphone may be muted.")
        print("      Check: System Settings -> Sound -> Input -> Razer Seiren V3 Mini")
        log.warning(f"{text_id}: RMS={peak_rms:.0f} -- below silence threshold ({RMS_SILENCE_THRESHOLD})")
        status = "low"
    elif peak_rms > RMS_CLIP_THRESHOLD:
        print("  [!] WARNING: Level too high -- microphone may be clipping.")
        print("      Reduce input gain in System Settings -> Sound -> Input.")
        log.warning(f"{text_id}: RMS={peak_rms:.0f} -- above clip threshold ({RMS_CLIP_THRESHOLD})")
        status = "clip"
    else:
        print("  Level OK.")
        log.info(f"{text_id}: level check passed (RMS={peak_rms:.0f})")
        return True
 
    proceed = ask(f"Level {status}. Proceed anyway? (y/n)", default="n").lower()
    return proceed in ("y", "yes", "o", "oui")


class Recoder:
    """
    Indeterminate-length audio recording via sounddevice.
    Start/stop controlled by Enter keypresses.
    Thread-safe chunk accumulation via Lock.
    """

    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS):
        self.sample_rate = sample_rate
        self.channels = channels
        self._chunks: list[np.ndarray] = []
        self._is_recording: bool = False
        self._stream: Optional[sd.InputStream] = None
        self._lock = threading.Lock()

    def _callback(
            self,
            indata: np.ndarray,
            frames: int,
            time_info,
            status: sd.CallbackFlags,
    ) -> None:
        """ Call back sounddevice: accumulate audio chunks thread safe"""
        if status:
            print(f"\n  [!] sounddevice status : {status}", file=sys.stderr)
            log.warning(f"sounddevice callback status: {status}")
        with self._lock:
            if self._is_recording:
                self._chunks.append(indata.copy())

    def start(self):
        self._chunks = []
        self._is_recording = True
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="int16",
            callback=self._callback,
        )
        self._stream.start()

    def stop(self):
        self._is_recording = False
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        with self._lock:
            if self._chunks:
                return np.concatenate(self._chunks, axis=0)
            return np.zeros((0, self.channels), dtype='int16')
        
    def duration(self, audio_data: np.ndarray) -> float:
        return len(audio_data) / self.sample_rate
    
def display_elapsed_timer(stop_event: threading.Event) -> None:
    start_time = time.time()
    while not stop_event.is_set():
        elapsed = time.time() - start_time
        print(f"\r  Recording: {int(elapsed//60):02d}:{int(elapsed%60):02d}",
               end="", flush=True)
        time.sleep(0.5)
    print()


def record_utterance(text_data: dict, take_number: int = 1) -> tuple[np.ndarray, float]:
    """
    Start a recording cycle for a specific text.

    Args:
        text_data   : dict containing 'id', 'raw' and 'normalized'
        take_number : numbers of trials (display only)

    Returns:
        (audio_data, duration_seconds) 
    """

    print(f"\n  {text_data['id']} -- {text_data.get('title', '').upper()}"
          + (f" [{text_data.get('category', '')}]" if text_data.get('category') else "")
          + f"  take #{take_number}")
    print("  " + "." * 90)

    jump = 0
    for line in text_data["normalized"].split(". "):
        if line.strip():
            phrase = line.strip().capitalize()
            if not phrase.endswith("."):
                phrase += "."

            line_wrapper = textwrap.wrap(
                phrase,
                width=90,
                break_long_words=False,
                break_on_hyphens=False
            )
            for lw in line_wrapper:
                print(f"    {lw}")            
            jump += 1
            
            if jump == 3:
                print()
                jump = 0

    if jump != 0:
        print()
    print("  " + "." * 90)

    if not check_input_level(text_data["id"]):
        log.warning(f"{text_data['id']} take #{take_number}: level check failed, proceeding anyway per experimenter choice")
        
    wait_for_enter("Press Enter to START recording...")
    log.info(f"{text_data['id']} take #{take_number}: recording started")

    recorder = Recoder()
    recorder.start()

    stop_timer = threading.Event()
    timer_thread = threading.Thread(target=display_elapsed_timer, args=(stop_timer,), daemon=True)
    timer_thread.start()

    input("     >> Press Enter to STOP recording...")

    stop_timer.set()
    timer_thread.join(timeout=1.0)

    audio_data = recorder.stop()
    duration = recorder.duration(audio_data)

    log.info(f"{text_data['id']} take #{take_number}: recording stopped, duration={duration:.2f}s")

    print(f"\n  Done -- {duration:.2f}s ({duration/60:.1f} min)")

    return audio_data, duration


# ----------------------------------------------------------------------------------------
# SAVE WAV + JSON
# ----------------------------------------------------------------------------------------

def save_recording(
        audio_data: np.ndarray,
        utterance: UtteranceSchema,
        audio_dir: Path,
        metadata_dir: Path,
) -> tuple[Path, Path]:
    """
    Save .wa file (PCM 16-bit) et associated JSON metadata

    Returns:
        (wav_path, json_path)
    """
    wav_path  = audio_dir / f"{utterance.filename}.wav"
    json_path = metadata_dir / f"{utterance.filename}.json"

    # save wav
    sf.write(
        str(wav_path),
        audio_data,
        SAMPLE_RATE,
        subtype=SUBTYPE,
    )
    with open(json_path, "w", encoding='utf-8') as f:
        json.dump(utterance.model_dump(), f, ensure_ascii=False, indent=2)

    log.info(f"Saved: {wav_path} duration={utterance.duration_seconds:.2f}s")
    return wav_path, json_path

# ----------------------------------------------------------------------------------------
# AUDIO PERIPERY (macOS / Apple Silicon)
# ----------------------------------------------------------------------------------------
def check_audio_device() -> None:
    section("Audio Device Check")
    try:
        device_info = sd.query_devices(kind='input')
        name = device_info['name']
        print(f"    Device    : {name}")
        print(f"    Channels  : {device_info['max_input_channels']} ")
        print(f"    SR        : {device_info['default_samplerate']} Hz")
        log.info(f"Audio device: {name} | SR={device_info['default_samplerate']} | ch={device_info['max_input_channels']}")

        if "razer" not in name.lower() and "seiren" not in name.lower():
            log.warning(f"Razer Seiren V3 Mini not detected as default input. Found: {name}")
            print("\n  [!] Razer Seiren V3 Mini not detected as default input.")
            print("      System Settings -> Sound -> Input -> select Razer.")
            print("      Press Enter to continue anyway, or Ctrl+C to quit.")
            input()
        else:
            print("  Razer Seiren V3 Mini detected.")
 
        if device_info["max_input_channels"] < 1:
            print("  [X] No input channels available.")
            sys.exit(1)

        sd.rec(int(0.1 * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=CHANNELS, dtype='int16')
        sd.wait()
        print("  Audio stream test passed.")
    except Exception as e:
        log.error(f"Audio device error: {e}")
        print(f"    [X] Adio device error : {e}")
        sys.exit(1)

# ----------------------------------------------------------------------------------------
# MAIN RECORDING LOOP
# ----------------------------------------------------------------------------------------

def run_session(
        speaker: SpeakerSchema,
        session_number: int,
        accent: str,
        audio_dir: Path,
        metadata_dir: Path,
        session_texts: dict[int, list[dict]],
) -> None:
    """
    Record all 4 texts of a session with validate/retake loop.
    Automatically skips texts that were already saved (resume support).
    """
    texts          = session_texts[session_number]
    session_id_str = f"ses-{session_number:02d}"

    # --- Resume detection ---
    completed = find_completed_texts(speaker,session_number, accent, audio_dir)
    if completed:
        print(f"\n  Resume detected -- already saved: {', '.join(sorted(completed))}")
        log.info(f"Session resume for {speaker.speaker_id}: completed={completed}")
    saved_count = len(completed)

    for text_id, text_data in enumerate(texts, start=1):
        tid = text_data['id']
        if tid in completed:
            print(f"\n  [{text_id}/4] {tid} -- already saved, skipping.")
            log.info(f"Skipping {tid} (already saved)")
            continue

        section(f"Texte {text_id}/4 - {text_data['id']} - Session {session_number}")
        take = 1

        while True:
            # -- Recording ---------------------------------------------------------------
            audio_data, duration = record_utterance(text_data, take_number=take)

            # -- Validation --------------------------------------------------------------
            print(f"\n Duration : {duration:.2f}s ({duration/60:.1f} min)")
            print("  +--------------------------------------------------+")
            print("  |  [V] Validate and save this recording            |")
            print("  |  [R] Réenregistrer (écraser la prise actuelle)   |")
            print("  +--------------------------------------------------+")

            if ask_choice("Votre choix", ["V", "R"]) == "V":
                filename = build_filename(speaker, session_number, text_data['id'], accent)
                utterance = UtteranceSchema(
                    utterance_id        =f"{speaker.speaker_id}_{tid}",
                    speaker_id          =speaker.speaker_id,
                    text_id             =text_data["id"],
                    text_raw            =text_data["raw"],
                    text_normalized     =text_data["normalized"],
                    duration_seconds    =round(duration, 4),
                    is_segmented        =False,
                    accent              =accent,
                    gender              =speaker.gender,
                    session_id          =session_id_str,
                    recording_timestamp =datetime.now().isoformat(),
                    sample_rate         =SAMPLE_RATE,
                    bit_depth           =BIT_DEPTH,
                    channels            =CHANNELS,
                    filename            =filename
                )
                wav_path, json_path = save_recording(
                    audio_data, utterance, audio_dir, metadata_dir
                )
                print(f"\n  Saved:")
                print(f"    WAV  -> {wav_path}")
                print(f"    JSON -> {json_path}")
                saved_count += 1
                log.info(f"Validated: {tid} take #{take} -> {wav_path.name}")
                break

            else:
                log.info(f"Retake requested: {tid} take #{take}")
                take += 1
                print(f"\n  Retake #{take} for {tid}...\n")

    print("\n" + "=" * 70)
    print(f" Session {session_number} complete -- {saved_count} files saved.".center(70))
    print("<3 THANK YOU! <3".center(70))
    print("=" * 70 + "\n")
    log.info(f"Session {session_number} complete for {speaker.speaker_id} -- {saved_count} files saved")


# ----------------------------------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------------------------------

def main() -> None:
    """ Main entry point of the script"""
    banner()

    # 1. Output directories
    audio_dir, metadata_dir, log_dir = ensure_output_dirs(Path("data"))


    # 2. Logger
    global log
    log = setup_logger(log_dir)
    log.info("=" * 50)
    log.info("Recording session started")

    # 3. Load and validate corpus
    section("Loading Corpus")
    corpus        = load_corpus(CORPUS_REGISTRY_PATH)
    session_texts = build_sessions_texts(corpus, SESSION_MAPPING)
    total         = sum(len(v) for v in session_texts.values())
    print(f"  {len(corpus)} texts in registry, {total} assigned across 4 sessions:")
 
    for ses_num, texts in session_texts.items():
        ids = ", ".join(f"{t['id']} ({t['title']})" for t in texts)
        print(f"    Session {ses_num} : {ids}")
    log.info(f"Corpus loaded: e{len(corpus)} texts, {total} assigned")

    # 4. Audio device check
    check_audio_device()

    # 5. Speaker registry (load existing)
    speaker_registry = load_speaker_registry(SPEAKER_REGISTRY_PATH)
    
    # 6. Speaker profile
    speaker = collect_speaker_profile(metadata_dir, speaker_registry)
    accent  = detect_accent(speaker.native_language, speaker.region)

    # 7. Session profile
    session_number = select_sesion(speaker, accent, metadata_dir)

    # 8. Save speaker to central registry (before recording, in case of crash)
    save_speaker_registry(speaker, accent, session_number, speaker_registry)
    print(f"  Speaker registry updated: {SPEAKER_REGISTRY_PATH}")
 
    print(f"\n  Starting Session {session_number} for {speaker.speaker_id}")
    print(f"  Accent: {accent.upper()}")
    wait_for_enter("Press Enter when the speaker is ready...")

    # 9. Recording loop
    try:
        run_session(speaker, session_number, accent, audio_dir, metadata_dir, session_texts)
    except KeyboardInterrupt:
        log.warning(f"Session interrupted by experimenter (Ctrl+C) -- {speaker.speaker_id} ses-{session_number:02d}")
        print("\n\n  Session interrupted. Partial data has been saved.")
        print("  Re-run the script to resume from where you left off.")
        sys.exit(0)
 
    log.info("Recording session ended cleanly")
    print("  Goodbye!")

if __name__ == "__main__":
    main() 