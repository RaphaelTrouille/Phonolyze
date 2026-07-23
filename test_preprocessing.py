"""
Quick validation of the preprocessing pipeline using a synthetic speech-like signal.
Run from the phonolyze/ root directory.
"""

import numpy as np
import soundfile as sf
from pathlib import Path
from preprocessing.denoiser import WaveletDenoiser, WaveletDenoiserConfig
from preprocessing.dynamics import Normalizer, NormalizerConfig, Compressor, CompressorConfig
from preprocessing.pipeline import PreprocessingPipeline


def make_synthetic_speech(duration: float = 3.0, sr: int = 44100) -> np.ndarray:
    """
    Synthetic signal that mimics speech: AM-modulated bandpass noise
    + low-level broadband noise floor.
    """
    t = np.linspace(0, duration, int(sr * duration))
 
    # Bandpass noise (100–8000 Hz) as "speech content"
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(len(t))
 
    # Very rough bandpass via two FIR-like ops (just for testing)
    from scipy.signal import butter, sosfilt
    sos = butter(4, [100, 8000], btype="bandpass", fs=sr, output="sos")
    speech_band = sosfilt(sos, noise)
 
    # Amplitude modulation at syllabic rate (4 Hz) → speech-like envelope
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 4 * t))
    signal = speech_band * envelope
 
    # Add noise floor
    noise_floor = 0.05 * rng.standard_normal(len(t))
    signal = signal + noise_floor
 
    # Normalise to -12 dBFS for test input
    signal = signal / np.max(np.abs(signal)) * 0.25
 
    return signal.astype(np.float32)
 
 
def rms_db(audio: np.ndarray) -> float:
    return 20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-10)
 
 
def peak_db(audio: np.ndarray) -> float:
    return 20 * np.log10(np.max(np.abs(audio)) + 1e-10)
 
 
# ── Tests ─────────────────────────────────────────────────────────────────────
 
def test_denoiser():
    print("\n=== Denoiser ===")
    sr = 44100
    audio = make_synthetic_speech(sr=sr)
    print(f"  Input  RMS: {rms_db(audio):.1f} dBFS")
 
    denoiser = WaveletDenoiser(WaveletDenoiserConfig(threshold=2.5e-3))
    audio_d = denoiser.process(audio, sr)
 
    print(f"  Output RMS: {rms_db(audio_d):.1f} dBFS")
    assert audio_d.shape == audio.shape, "Shape mismatch after denoising"
    assert np.max(np.abs(audio_d)) < 1.0,  "Clipping after denoising"
    print("  ✓ Denoiser OK")
 
 
def test_compressor():
    print("\n=== Compressor ===")
    sr = 44100
 
    # Signal with real transients: loud bursts + quiet background
    rng = np.random.default_rng(42)
    audio = np.zeros(sr * 3, dtype=np.float32)
    # quiet floor
    audio += 0.01 * rng.standard_normal(len(audio)).astype(np.float32)
    # 5 loud transient bursts at -6 dBFS
    for onset in [0.3, 0.8, 1.3, 1.8, 2.3]:
        s = int(onset * sr)
        burst_len = int(0.05 * sr)
        audio[s:s+burst_len] += 0.5 * rng.standard_normal(burst_len).astype(np.float32)
 
    dr_before = peak_db(audio) - rms_db(audio)
    print(f"  Dynamic range before: {dr_before:.1f} dB")
 
    # Aggressive settings to clearly demonstrate compression
    comp = Compressor(CompressorConfig(threshold_db=-20, ratio=8.0, attack_ms=5.0))
    audio_c = comp.process(audio, sr)
 
    dr_after = peak_db(audio_c) - rms_db(audio_c)
    print(f"  Dynamic range after:  {dr_after:.1f} dB")
 
    assert audio_c.shape == audio.shape
    assert peak_db(audio_c) <= peak_db(audio) + 0.5, "Peak should not increase significantly"
    print("  ✓ Compressor OK")
 
 
def test_normalizer():
    print("\n=== Normalizer ===")
    import pyloudnorm as pyln
 
    sr = 44100
    audio = make_synthetic_speech(sr=sr)
 
    meter = pyln.Meter(sr)
    lufs_before = meter.integrated_loudness(audio)
    print(f"  LUFS before: {lufs_before:.1f}")
 
    norm = Normalizer(NormalizerConfig(target_lufs=-20.0))
    audio_n, metrics = norm.process(audio, sr)
 
    print(f"  LUFS after:  {metrics['lufs_after']:.1f}")
    assert abs(metrics["lufs_after"] - (-20.0)) < 1.0, "LUFS target not reached"
    assert np.max(np.abs(audio_n)) <= 1.0, "Clipping after normalization"
    print("  ✓ Normalizer OK")
 
 
def test_full_pipeline():
    print("\n=== Full Pipeline ===")
    sr = 44100
    audio = make_synthetic_speech(sr=sr)
 
    # Save to temp file
    tmp_in  = Path("/tmp/test_input.wav")
    tmp_out = Path("/tmp/test_output.wav")
    sf.write(tmp_in, audio, sr)
 
    pipeline = PreprocessingPipeline()
    audio_out, sr_out, report = pipeline.process_file(tmp_in, tmp_out)
 
    assert tmp_out.exists(), "Output file not created"
    assert sr_out == sr
    assert audio_out.shape[0] == audio.shape[0]
 
    print(f"  Report: {report}")
    print("  ✓ Full pipeline OK")
 
 
if __name__ == "__main__":
    test_denoiser()
    test_compressor()
    test_normalizer()
    test_full_pipeline()
    print("\n All tests passed. \n")