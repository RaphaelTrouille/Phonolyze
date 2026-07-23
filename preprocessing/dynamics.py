"""
Compressor & Normalizer - Phonolyze preprocessing
--------------------------------------------------------
Two complementary modules:

    Compressor      - Dynamic range compression (DRC)
                      Reduces amplitude while preserving loudness structure.
                      Ensures a stable speech envelope across speakers and recording sessions.

    Normalizer      - Loudness normalization to a target LUFS (EBU R128 standard).
                      Ensures consistent perceptual loudness across all stimuli.

Typical pipeline: raw audio -> Denoiser -> Compressor -> Normalizer
"""

import numpy as np
import soundfile as sf
import pyloudnorm as pyln
from pathlib import Path
from dataclasses import dataclass

# -------------------------------------------------------------------------------------
# Compressor
# -------------------------------------------------------------------------------------

@dataclass
class CompressorConfig:
    """
    Standard dynamic range compressor parameters.

    threshold_db : float
        Level (dBFS) above which compression is applied.
        -20dB is a reasonable starting point for speech.

    ratio : float
        Compression ratio (input_db : output_db above threshold)
        4:1 is standard for speech compression
        2:1 = gentle;   8:1 = strong;   inf:1 = limiting.

    attack_ms : float
        Time (ms) for the gain to decrease after signal exceeds threshold.
        Fast attack (5ms) catches transients; slow (50ms) preserves them.

    release_ms : float
        Time (ms) for the gain to recover after signal drops below threshold.
        100-200ms is natural-sounding for speech.

    makeup_gain_db : float
        Gain (dB) applied after compression to compensate for loudness loss.
        Set to 0 if Normalizer is used dowstream (it will handle loudness).
    """
    threshold_db: float = -20.0
    ratio: float = 4.0
    attack_ms: float = 10.0
    release_ms: float = 150.0
    makeup_gain_db: float = 0.0

class Compressor:
    """
    Sample-accurate dynamic range compressor for speech.

    Usage
    -----
    comp = Compressor()
    audio_comp, sr = comp.process_file("recording.wav", "recording_comp.wav")
    """

    def __init__(self, config: CompressorConfig = None):
        self.config = config or CompressorConfig()

    def process(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Compress a numpy array.

        Parameters
        ----------
        audio : np.ndarray
            Audio signal (n_samples,) or (n_samples, n_channels).
        sr : int
            Sample rate in Hz.

        Returns
        -------
        np.ndarray
            Compressed audio, same shape as input.
        """
        cfg = self.config

        # Precompute time constants as sample coefficient
        attack_coef  = np.exp(-1 / (sr * cfg.attack_ms  / 1000))
        release_coef = np.exp(-1 / (sr * cfg.release_ms / 1000))

        # Handle stereo: Process each channel independently
        if audio.ndim == 2:
            return np.stack([
                self._compress_channel(audio[:, ch], attack_coef, release_coef)
                for ch in range(audio.shape[1])
            ], axis=1)
    
        return self._compress_channel(audio, attack_coef, release_coef)
    
    def _compress_channel(self, audio: np.ndarray, attack_coef: float, release_coef: float) -> np.ndarray:
        cfg = self.config
        threshold_linear = 10 ** (cfg.threshold_db   / 20.0)
        makeup_linear    = 10 ** (cfg.makeup_gain_db / 20.0)

        n = len(audio)
        gain_db = np.zeros(n)
        envelope = 0.0

        for i in range(0, n):
            level = abs(audio[i])
            # Envelope follower with attack/release
            if level >  envelope:
                envelope  = attack_coef * envelope + (1 - attack_coef) * level
            else:
                envelope = release_coef * envelope + (1 - release_coef) * level

            # Gain computation in dB
            if envelope > threshold_linear:
                envelope_db = 20 * np.log10(envelope + 1e-10)
                over_db = envelope_db - cfg.threshold_db
                gain_db[i] = -(over_db * (1 - 1 / cfg.ratio))
            else:
                gain_db[i] = 0.0
        
        gain_linear = 10 ** (gain_db / 20) * makeup_linear
        return audio * gain_linear

    def process_file(self, input_path: str | Path, output_path: str | Path = None) -> tuple[np.ndarray, int]:
        """Load, compress, optionally save. Returns (audio, sr)."""
        input_path = Path(input_path)
        audio, sr = sf.read(input_path, always_2d=False)
        audio_comp = self.process(audio, sr)

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, audio_comp, sr, subtype='PCM_16')
            print(f"[Compressor] Saved: {output_path}")

        return audio_comp, sr
    
    def process_batch(self, input_dir: str | Path, output_dir: str | Path, pattern: str ="*.wav") -> list[Path]:
        """Process all matching files in a directory."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        processed = []
        for f in sorted(input_dir.glob(pattern)):
            out = output_dir / f.name
            self.process_file(f, out)
            processed.append(out)

        print(f"[Compressor] Processed {len(processed)} filed -> {output_dir}")
        return processed
    
# -------------------------------------------------------------------------------------
# Normalizer
# -------------------------------------------------------------------------------------

@dataclass
class NormalizerConfig:
    """
    Loudness normalization parameters (EBU R128 / ITU-R BS.1770).

    target_lufs : float
        Target integrated loudness in LUFS (Loudness Units Full Scale).
        -23.0 LUFS = EBU R128 broadcast standard.
        -16.0 LUFS = common for speech research stimuli.
        Recommended for cortical tracking experiments: -20.0 LUFS

    peak_ceiling_db : float
        Maximum true peak level (dBFS) after normalization.
        -1.0 dBFS = safe headroom to avoid clipping.
        Set to ?one to skip peak limiting.

    block_size : float
        Analysis block size in seconds (pyloudnorm default: 0.4s).
    """
    target_lufs:     float = -20.0
    peak_seiling_db: float = -1.0
    block_size:      float = 0.4

class Normalizer:
    """
    EBU R128 loudness normalizer for speech stimuli.

    Measures integrated loudness (LUFS), computes the required gain,
    and optionally applies a true peak ceiling.

    Usage
    -----
    norm = Normalizer()
    audio_norm, sr = norm("recording.wav", "recording_norm.wav")

    # Get loudness info without saving
    loudness_info = norm.measure("recording.wav")
    """
    def __init__(self, config: NormalizerConfig = None):
        self.config = config or NormalizerConfig()

    def measure(self, audio: np.ndarray, sr: int) -> dict:
        """
        Measure loudness of an audio signal.

        Returns
        -------
        dict with keys:
            integrated_lufs  : float - (LUFS)
            true_peak_db.    : float - (dBFS)
            dynamic_range    : float - estimated dynamic range (dB)
        """
        meter     = pyln.Meter(sr, block_size=self.config.block_size)
        loudness  = meter.integrated_loudness(audio)
        true_peak = 20 * np.log10(np.max(np.abs(audio)) + 1e-10)
        rms       = 20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-10)

        return {
            "integrated_lufs": loudness,
            "true_peak_db": true_peak,
            "dynamic_range": true_peak - rms,
        }
    
    def process(self, audio: np.ndarray, sr:int) -> tuple[np.ndarray, dict]:
        """
        Normalize audio to target LUFS.

        Returns
        -------
        (audio_normalized, metrics_dict)
        metrics_dict contains before/after loudness measurements.
        """
        cfg = self.config
        meter = pyln.Meter(sr, block_size=cfg.block_size)

        # Measure before
        loudness_before = meter.integrated_loudness(audio)

        # Compute required gain
        gain_db    = cfg.target_lufs - loudness_before
        audio_norm = audio * (10 ** (gain_db / 20.0))

        # True peak ceiling
        if cfg.peak_seiling_db is not None:
            ceiling_linear = 10 ** (cfg.peak_seiling_db / 20.0)
            true_peak = np.max(np.abs(audio_norm))
            if true_peak > ceiling_linear:
                audio_norm = audio_norm * (ceiling_linear / true_peak)
        
        # Measure after
        loudness_after = meter.integrated_loudness(audio_norm)

        metrics = {
            "lufs_before": loudness_before,
            "lufs_after":  loudness_after,
            "gain_applied_db": gain_db,
            "true_peak_db": 20 * np.log10(np.max(np.abs(audio_norm)) + 1e-10),
        }
        return audio_norm, metrics
    
    def process_file(
            self,
            input_path: str | Path,
            output_path: str| Path = None,
            verbose: bool = True
    ) -> tuple[np.ndarray, int, dict]:
        """Load, normalize, optionally save. Returns (audio, sr, metrics)"""
        input_path  = Path(input_path)
        audio, sr = sf.read(input_path, always_2d=False)
        audio_norm, metrics = self.process(audio, sr)

        if verbose:
            print(
                f"[Normalizer] {input_path.name} |"
                f"{metrics['lufs_before']} -> {metrics['lufs_after']} LUFS "
                f"(gain: {metrics['gain_applied_db']:+.1f} dB)"
                )

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, audio_norm, sr, subtype='PCM_16')
            print(f"[Normalizer] Saved: {output_path}")

        return audio_norm, sr, metrics
    
    def process_batch(
            self,
            input_dir: str | Path,
            output_dir:str | Path,
            pattern: str = "*.wav"
    ) -> list[dict]:
        """
        Normalize all matching filers. Returns list of metrics dicts.
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        results = []

        for f in sorted(input_dir.glob(pattern)):
            out = output_dir / f.name
            _, _, metrics = self.process_file(f, out)
            metrics['file'] = f.name
            results.append(metrics)
        
        print(f"[Normalizer] Processed {len(results)} files -> {output_dir}")
        return results
