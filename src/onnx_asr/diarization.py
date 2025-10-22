"""Base diarization classes."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from onnx_asr.utils import OnnxSessionOptions


@dataclass
class DiarizationSegment:
    """Diarization segment with speaker label."""

    start: float  # Start time in seconds
    end: float  # End time in seconds
    speaker: int  # Speaker ID (0, 1, 2, ...)


@dataclass
class DiarizationResult:
    """Complete diarization result for an audio file."""

    segments: list[DiarizationSegment]
    num_speakers: int


class Diarization(ABC):
    """Base diarization class."""

    def __init__(self, model_files: dict[str, Path], onnx_options: OnnxSessionOptions):
        """Initialize diarization model."""
        self._model_files = model_files
        self._onnx_options = onnx_options

    @staticmethod
    @abstractmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        """Get required model files."""
        ...

    @abstractmethod
    def diarize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        sample_rate: int = 16000,
    ) -> list[DiarizationResult]:
        """Perform diarization on a batch of waveforms.

        Args:
            waveforms: Array of audio waveforms (batch_size, max_length)
            waveforms_len: Length of each waveform in samples (batch_size,)
            sample_rate: Sample rate of the audio

        Returns:
            List of diarization results, one per waveform

        """
        ...

    def diarize(
        self,
        waveform: npt.NDArray[np.float32],
        sample_rate: int = 16000,
    ) -> DiarizationResult:
        """Perform diarization on a single waveform.

        Args:
            waveform: Audio waveform (length,)
            sample_rate: Sample rate of the audio

        Returns:
            Diarization result with speaker segments

        """
        waveforms = waveform[np.newaxis, :]
        waveforms_len = np.array([len(waveform)], dtype=np.int64)
        results = self.diarize_batch(waveforms, waveforms_len, sample_rate)
        return results[0]
