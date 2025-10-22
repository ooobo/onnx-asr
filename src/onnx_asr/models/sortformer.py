"""Sortformer diarization model implementation."""

import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import onnxruntime as rt

from onnx_asr.diarization import Diarization, DiarizationResult, DiarizationSegment
from onnx_asr.preprocessors import Resampler
from onnx_asr.utils import OnnxSessionOptions, is_float32_array, is_int64_array


class SortformerDiarization(Diarization):
    """Sortformer speaker diarization model.

    Sortformer is an end-to-end neural diarization model based on Transformer encoders.
    It directly predicts speaker labels for audio segments.
    """

    def __init__(self, model_files: dict[str, Path], onnx_options: OnnxSessionOptions):
        """Create Sortformer diarization model.

        Args:
            model_files: Dict with paths to model files (encoder.onnx, decoder.onnx, config.json)
            onnx_options: Options for onnxruntime InferenceSession

        """
        super().__init__(model_files, onnx_options)

        # Load config
        if "config" in model_files:
            with model_files["config"].open("rt", encoding="utf-8") as f:
                self.config = json.load(f)
        else:
            self.config = {}

        # Load ONNX models
        self._encoder = rt.InferenceSession(str(model_files["encoder"]), **onnx_options)
        self._decoder = rt.InferenceSession(str(model_files["decoder"]), **onnx_options)

        # Get configuration
        self._sample_rate = self.config.get("sample_rate", 16000)
        self._max_speakers = self.config.get("max_speakers", 4)
        self._window_length = self.config.get("window_length", 0.5)  # seconds
        self._shift_length = self.config.get("shift_length", 0.25)  # seconds
        self._threshold = self.config.get("threshold", 0.5)  # speaker activity threshold

        # Initialize resampler if needed
        self._resampler = Resampler(self._sample_rate, onnx_options)

    @staticmethod
    def _get_model_files(quantization: str | None = None) -> dict[str, str]:
        """Get required model files.

        Args:
            quantization: Quantization type (not used for now)

        Returns:
            Dictionary mapping file roles to filenames

        """
        return {
            "encoder": "encoder.onnx",
            "decoder": "decoder.onnx",
            "config": "config.json",
        }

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
        # Resample if needed
        if sample_rate != self._sample_rate:
            waveforms, waveforms_len = self._resampler(waveforms, waveforms_len, sample_rate)

        results = []
        batch_size = len(waveforms_len)

        for i in range(batch_size):
            # Get single waveform
            audio_length = int(waveforms_len[i])
            audio = waveforms[i : i + 1, :audio_length]
            length = waveforms_len[i : i + 1]

            # Encode audio
            encoded, encoded_len = self._encoder.run(
                ["encoded", "encoded_len"],
                {"audio_signal": audio, "length": length},
            )
            assert is_float32_array(encoded) and is_int64_array(encoded_len)

            # Decode to get speaker probabilities
            (speaker_probs,) = self._decoder.run(
                ["speaker_probs"],
                {"encoder_output": encoded, "length": encoded_len},
            )
            assert is_float32_array(speaker_probs)

            # Convert probabilities to segments
            segments = self._postprocess_speaker_probs(speaker_probs[0], encoded_len[0])
            num_speakers = self._count_active_speakers(speaker_probs[0])

            results.append(DiarizationResult(segments=segments, num_speakers=num_speakers))

        return results

    def _postprocess_speaker_probs(
        self, speaker_probs: npt.NDArray[np.float32], length: int
    ) -> list[DiarizationSegment]:
        """Convert speaker probabilities to diarization segments.

        Args:
            speaker_probs: Speaker probabilities (time_steps, num_speakers)
            length: Valid length of the sequence

        Returns:
            List of diarization segments

        """
        segments = []

        # Get time resolution (how many seconds per frame)
        # This depends on the model's subsampling factor and window size
        time_per_frame = self._shift_length

        # Threshold probabilities to get speaker activity
        speaker_activity = speaker_probs[:length] > self._threshold  # (time_steps, num_speakers)

        # For each speaker, find continuous segments
        for speaker_id in range(self._max_speakers):
            activity = speaker_activity[:, speaker_id]

            # Find start and end of each segment
            changes = np.diff(np.concatenate([[False], activity, [False]]).astype(int))
            starts = np.where(changes == 1)[0]
            ends = np.where(changes == -1)[0]

            # Create segments
            for start, end in zip(starts, ends):
                start_time = float(start * time_per_frame)
                end_time = float(end * time_per_frame)

                # Filter out very short segments (< 0.1 seconds)
                if end_time - start_time >= 0.1:
                    segments.append(
                        DiarizationSegment(
                            start=start_time,
                            end=end_time,
                            speaker=speaker_id,
                        )
                    )

        # Sort segments by start time
        segments.sort(key=lambda x: x.start)

        return segments

    def _count_active_speakers(self, speaker_probs: npt.NDArray[np.float32]) -> int:
        """Count number of active speakers.

        Args:
            speaker_probs: Speaker probabilities (time_steps, num_speakers)

        Returns:
            Number of speakers detected

        """
        # A speaker is considered active if they have any frame with probability > threshold
        max_probs = speaker_probs.max(axis=0)  # (num_speakers,)
        active_speakers = (max_probs > self._threshold).sum()
        return int(active_speakers)
