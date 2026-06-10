from pydantic import BaseModel, Field, field_validator
from typing import Literal
import re

class SpeakerSchema(BaseModel):
    """Blueprint for speaker sociolinguistic metadata."""
    speaker_id: str = Field(..., description="Unique ID, format: SPK_XXX")
    age: int = Field(..., ge=18, le=100, description="Age must be between 18 and 100")
    gender: Literal["M", "F"] = Field(..., description="Gender identity: M, F")
    native_language: str = Field(..., description="Speaker's first language (L1)")
    region: str = Field(..., description="Geographical region of native speaking")
    french_level: Literal["A1", "A2", "B1", "B2", "C1", "C2"] = Field(
        ..., description="CEFR level of French proficiency")
    experience: float = Field(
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
