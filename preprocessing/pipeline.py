"""
Preprocessing Pipeline - Phonolyze
-------------------------------------
Combines Denoiser -> Compressor -> Normalizer into a single callable pipeline.

Usage
-----
# Default pipeline (recommended settings for speech EEG stimuli)
pipeline = Pipeline()
audio_out, sr = pipeline.process_file("raw/speaker_fr.wav, "processed/speaker_fr.wav")

# Batch processing
pipeline.process_batch("raw/", "processed/")

# Custom config
from preprocessing.denoiser     import DenoiserConfig
from preprocessing.dynamics     import CompressorConfig, NormalizerConfig

pipeline = PreprocessingPipeline(
    denoiser_config   = DenoiserConfig(prop_decrease=0.3),
    compressor_config = CompressorConfig(ratio=6.0),
    normalizer_config = NormalizerConfig(target_lufs=-20.0),
)
"""

from pathlib import Path
import numpy as np
import soundfile as sf

from preprocessing.denoiser import Denoiser, DenoiserConfig, WaveletDenoiser, WaveletDenoiserConfig
from preprocessing.dynamics import Compressor, Normalizer, CompressorConfig, NormalizerConfig

class PreprocessingPipeline:
    """
    Full preprocessing pipeline:
        raw_audio -> Denoiser -> Compressor -> Normalizer -> processed audio

        Each step is independently configurable and can be disabled via
        the 'steps' parameter.

        Parameters
        ----------
        denoiser_config    : DenoiserConfig   | None (None = default config)
        compressor_config  : CompressorConfig | None
        normalizer_config  : NormalizerConfig | None
        steps              : list of str - subset of ['denoise', 'compress', 'normalize']
                             Default: all three steps
    """

    def __init__(self,
        denoiser_config:   WaveletDenoiserConfig = None,
        compressor_config: CompressorConfig = None,
        normalizer_config: NormalizerConfig = None,
        steps: list[str] = None,
    ):
        self.steps = steps or ['denoise',
                                'compress',
                                'normalize',
                                ]
        self.denoiser = WaveletDenoiser(denoiser_config) if 'denoise' in self.steps else None
        self.compressor = Compressor(compressor_config) if 'compress' in self.steps else None
        self.normalizer = Normalizer(normalizer_config) if 'normalize' in self.steps else None
        
    def process(self, audio: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
        """
        Run the full pipeline on a numpy array.

        Returns
        -------
        (audio_processed, report)
        report: deict with per-step metrics
        """
        report = {}
        current = audio


        if self.compressor:
            current = self.compressor.process(current, sr)
            report["compress"] = {"applied": True}
        
        if self.normalizer and WaveletDenoiserConfig.target_rms == None:
            current, norm_metrics = self.normalizer.process(current, sr)
            report["normalize"] = norm_metrics

        if self.denoiser:
            current = self.denoiser.process(current, sr)
            report["denoise"] = {'applied': True}
        
        return current, report
    
    def process_file(
            self,
            input_path: str | Path,
            output_path: str | Path = None,
            verbose: bool = True,
    ) -> tuple[np.ndarray, int, dict]:
        """
        Load a file, run the pipeline, optionally save the result.

        Returns
        -------
        (audio_processed, sample_rate, report)
        """
        input_path = Path(input_path)
        audio, sr  = sf.read(input_path, always_2d=False)

        if verbose:
            print(f"\n[Pipeline] Processing= {input_path.name}")
            print(f"        Steps: {' -> '.join(self.steps)}")

        audio_out, report = self.process(audio, sr)

        if output_path:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(output_path, audio_out, sr, subtype='PCM_16')
            if verbose:
                print(f"[Pipeline] Saved : {output_path}")
        if verbose and "normalize" in report:
            m = report["normalize"]
            print(
                f"[Pipeline] Loudness: {m['lufs_before']:.1f} -> {m['lufs_after']:.1f} LUFS"
            )

        return audio_out, sr, report
    
    def process_batch(self,
                      input_dir:  str | Path,
                      output_dir: str | Path,
                      pattern: str = "*.wav",
                      ) -> list[dict]:
        """
        Process all matching files in input_dir, save to output_dir.

        Rturns
        ------
        List of report dicts (one per file)
        """
        input_dir = Path(input_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(input_dir.glob(pattern))
        if not files:
            print(f"[Pipeline] No files matchin '{pattern}' in {input_dir}")
            return []
        
        all_reports = []
        for i, f in enumerate(files, 1):
            print(f"\n[Pipline] [{i}/{len(files)}]", end= " ")
            out = output_dir /f.name
            _,_, report = self.process_file(f, out)
            report["file"] = f.name
            all_reports.append(report)
        
        print(f"[Pipeline] Done. {len(all_reports)} files -> {output_dir}")
        return all_reports
    