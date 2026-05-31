from pydantic import ValidationError
try:
    from metadata.schema import SpeakerSchema
except ModuleNotFoundError:
    from schema import SpeakerSchema

def validate_speaker_data(data: dict) -> SpeakerSchema | None:
    """Validates raw speaker dictionary against the SpeakerSchema."""
    try:
        # Attent to intensiate the schema with incoming data
        speaker = SpeakerSchema(**data)
        return speaker
    except ValidationError as e:
        print(f"Validation failedfor speaker: {data.get('speaker_id', 'UNKNOWN')}")
        # Iterate and print out each specific structural violation
        for error in e.errors():
            print(f"    - Field '{error['loc'][0]}': {error['msg']}")
        return None
    

# --- Local test ---
if __name__ == "__main__":
    print("--- Test 1: Perfect Metadata ---")
    valid_mock = {
        "speaker_id": "SPK_001",
        "age": 30,
        "gender": "F",
        "native_language": "English",
        "region": "North America",
        "french_level": "B2",
        "experience": 5.0
    }

    result = validate_speaker_data(valid_mock)
    if result:
        print("Validation passed!")
    else:
        print("Validation failed!")

    print("\n--- Test 2: Invalid Metadata ---")
    invalid_mock = {
        "speaker_id": "SPK_0A",       # Invalid ID format
        "age": "thirty-two",          # Invalid age
        "gender": "male",             # Invalid gender
        "native_language": "English",
        "region": "North America",
        "french_level": "D2",         # Invalid CEFR level    
        "experience": -5.0            # Invalid experience (negative value)
    }

    validate_speaker_data(invalid_mock)