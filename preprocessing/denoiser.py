"""
Denoiser - Phonolyse preprocessing
--------------------------------------
Specral denoising via noisereducer (stationary + non-stationary noise).
Designed for clean studio recordings : conservative settings to avoid
speech distortion.
"""

import numpy as np
import soundfile as sf
import noisereduce as nr
import pywt
from pathlib import Path
from dataclasses import dataclass, field

@dataclass
class DenoiserConfig:
    """
    Parameters for the denoiser.

    stationary : bool
        True -> assumes noise is stationary (AC hum, room tone).
                Faster, less aggressive.

        False -> non-stationary noise reduction (more adaptative).
                 Better for variable background noise.

    prop_decrease : float [0.0 - 1.0]
        Proportion of noise reduction applied.
        0.5 = conservative (recommended for clean recordings)
        1.0 = full reduction (risk of musical noise artifacts)

    freq_masq_smooth_hz : int
        Smoothing of the frequency mask in Hz.
        Higher = smoother but less precise denoising.

    time_mask_smooth_ms : int
        Smoothing of the time mask in ms.
        Higher = smoother transitions, fewer artifacts.

    n_fft : int
    FFT window size. 2024 is standard for speech (=46ms @ 44.1kHz)
    """
    stationary: bool = True
    prop_decrease: float = 0.3
    freq_mask_smooth_hz: int = 1000
    time_mask_smooth_hz: int = 500
    n_fft: int = 2048

class Denoiser:
    """
    Spectral noise reduction for speech recordings.

    Usage
    -----
    denoiser = Denoiser()
    denoiser.save("recording.wav", "recording_denoised.wav")
    """

    def __init__(self, config: DenoiserConfig= None):
        self.config = config or DenoiserConfig()

    def process(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Denoise a numpy array.

        Parameters
        ----------
        audio : np.ndarray
            Audio signal, shape (n_samples,) or (n_samples, n_channels).
        sr : int
            Sample rate in Hz.

        Returns
        -------
        np.ndarray
            Denoiser audio signal, same shape as input.
        """
        cfg = self.config

        # Handle stereo: process each channel independently
        if audio.ndim == 2:
            return np.stack([
                self._denoise_channel(audio[:, ch], sr)
                for ch in range(audio.shape[1])
            ], axis=1)
        return self._denoise_channel(audio, sr)
    
    def _denoise_channel(self, audio: np.ndarray, sr: int) -> np.ndarray:
        cfg = self.config
        return nr.reduce_noise(
            y=audio,
            sr=sr,
            stationary=cfg.stationary,
            prop_decrease=cfg.prop_decrease,
            freq_mask_smooth_hz=cfg.freq_mask_smooth_hz,
            time_mask_smooth_ms=cfg.time_mask_smooth_hz,
            n_fft=cfg.n_fft
        )
    
    def process_file(self, input_path: str | Path, output_path: str | Path = None)-> tuple[np.ndarray, int]:
        """
        Load a .wav file, denoise it optionally save it.

        Returns
        -------
        (audio_denoised, sample_rate)
        """
        input_path = Path(input_path)
        audio, sr = sf.read(input_path, always_2d=False)
        audio_denoised = self.process(audio, sr)

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, audio_denoised, sr, subtype='PCM_16')
            print(f"[Denoiser] Saved: {output_path}")

        return audio_denoised, sr
    
    def process_batch(self, input_dir: str | Path, output_dir: str | Path, pattern: str = "*.wav") -> list[Path]:
        """
        Process all audio files in a directory.

        Retunrs
        -------
        List of output file paths.
        """
        input_dir  = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        processed = []
        files = list(input_dir.glob(pattern))
        if not files:
            print(f"[Denoiser] No files matching '{pattern}' '{input_dir}'")
            return processed
        
        for f in files:
            out = output_dir / f.name
            self.process_file(f, out)
            processed.append(out)

        print(f"[Denoiser] Processed {len(processed)} files -> {output_dir}")
        return processed
    
@dataclass
class WaveletDenoiserConfig:
    """
    Parameters for the wavelet denoiser.

    wavelet_families : list[str]
        Wavelet families to average over.
        Default: same 8 families.
        Symplets (sym) and Daubechies (db) of high order are well suited
        to smooth speech signals.

    level : int
        Decomposition depth. 7 is standard at 44.1 kHz
        (covers ~170Hz - 22kHz in 7 subbands).

    threshold : float
        Hard threshold on wavelet coefficients.
        Coefficients with |c| < threshold are zeroed.
        Default: 2.5e-3
        Increase (e.g. 5e-3) for noisier recordings,
        decrease (e.g. 1e-3) for very clean ones.

    quantum : int
        Block size in samples (must be a power of 2).
        2^18 = 262144 (~6s @ 44.1kHz)

    target_rms : float | None
        If set, normalizes output RMS to this value after denoising.
        None = skip normalization (Normalizer handles it downstream)
    """
    wavelet_families: list = field(default_factory=lambda: [
        'sym10', 'sym12', 'sym14', 'sym16',
        'db11',  'db13',  'db15',  'db17',
    ])
    level: int = 7
    threshold: float = 5e-4
    quantum: int = 2 ** 18
    target_rms: float | None 

class WaveletDenoiser:
    """
    Multi-family wavelet denoiser for clean speech recordings.

    Usage
    -----
    denoiser = WaveletDenoiser()
    audio_clean = denoiser.process(audio, sr)
    denoiser.process("recording.wav, "recording_denoised.wav")
    denoiser.process_batch("raw/", "denoised/")
    """

    def __init__(self, config: WaveletDenoiserConfig = None):
        self.config = config or WaveletDenoiserConfig()

    def process(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """
        Denoise a numpy audio array.

        Parameters
        ----------
        audio : np.ndarray  shape (n_samples,) or (n_samples, n_channels)
        sr    : int         sample rate (used only for reporting)

        Returns
        -------
        np.ndarray  denoised signal, same shape as input.
        """

        if audio.ndim == 2:
            return np.stack([
                self._denoise_channel(audio[:, ch])
                for ch in range(audio.shape[1])
            ], axis = 1)
        return self._denoise_channel(audio)
    
    def process_file(
            self,
            input_path: str | Path,
            output_path: str | Path,
            verbose: bool = True,
    ) -> tuple[np.ndarray, int]:
        """Load, denoise, optionally save. Returns (audio_denoised, sr)"""
        input_path = Path(input_path)
        audio, sr = sf.read(input_path, always_2d=False)

        if verbose:
            print(f"[Denoiser] Processing {input_path.name}")
        
        audio_denoised = self.process(audio, sr)

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, audio_denoised, samplerate=sr, subtype='PCM_16')
            if verbose:
                print(f"[Denoiser] Saved: {output_path}")

        return audio_denoised, sr
    
    def process_batch(
            self,
            input_dir: str | Path,
            output_dir: str | Path,
            pattern: str = "*.wav",
    ) -> list[Path]:
        """Process all matching files in a directory."""
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(input_dir.glob(pattern))
        if not files:
            print(f"[Denoiser] No files matching '{pattern} in {input_dir}")
            return []
        processed = []
        for f in files:
            out = output_dir / f.name
            self.process_file(f, out)
            processed.apped(out)

        print(f"[Denoiser] Done. {len(processed)} files -> {output_dir}")
        return processed
    
    # ------------------------------------------------------------------------------
    # Core algorithm
    # ------------------------------------------------------------------------------
    
    def _denoise_channel(self, audio: np.ndarray) -> np.ndarray:
        """
        Mathieu Bourguignon denoising code:
            multi-wavelet averaging loop (single channel)
        """
        cfg     = self.config
        tmax    = len(audio)
        quantum = cfg.quantum

        # Pad to multiple of quantum
        tadd   = (quantum - tmax % quantum) % quantum
        padded = np.concatenate([audio, np.zeros(tadd)])
        nsteps = len(padded) // quantum

        accumulator = np.zeros(tmax, dtype= np.float64)

        for wavelet in cfg.wavelet_families:
            reconstructed = np.zeros_like(padded)

            for step in range(nsteps):
                start = step * quantum
                block = padded[start : start + quantum]

                # Wavelet decomposition
                coeffs = pywt.wavedec(block, wavelet, level=cfg.level)

                # Hard thresholding on ALL coefficient arrays
                coeffs_thresh = [
                    pywt.threshold(c, cfg.threshold, mode="soft")
                    for c in coeffs
                ]

                # Reconstruction
                reconstructed[start : start + quantum] = pywt.waverec(
                    coeffs_thresh, wavelet
                )[:quantum]     # waverec may add 1 sample, trim to block size
                
            accumulator += reconstructed[:tmax]
        result = accumulator / len(cfg.wavelet_families)

        if cfg.target_rms is not None:
            current_rms = np.sqrt(np.mean(result ** 2))
            if current_rms > 1e-10:
                result = result * (cfg.target_rms / current_rms)
        peak = np.max(np.abs(result))
        if peak > 1.0:
            result = result / peak * .99
        return result.astype(audio.dtype)
                