"""Demo: Speaker Diarization with Sortformer + ASR with Parakeet.

This demo shows how to use Sortformer for speaker diarization combined with
Parakeet ASR to create a complete "who said what" transcript.

Requirements:
    1. First export Sortformer model to ONNX:
       python scripts/export_sortformer.py --model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx

    2. Install dependencies:
       pip install onnx-asr[cpu,hub] soundfile numpy

Usage:
    python examples/demo_sortformer_diarization.py --audio test.wav --sortformer-path sortformer-onnx
"""

import argparse
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except ImportError:
    sf = None


def load_audio(audio_path: str) -> tuple[np.ndarray, int]:
    """Load audio file.

    Args:
        audio_path: Path to audio file

    Returns:
        Tuple of (waveform, sample_rate)

    """
    if sf is not None:
        waveform, sample_rate = sf.read(audio_path, dtype="float32")
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1)  # Convert stereo to mono
        return waveform, sample_rate
    else:
        # Fallback to onnx_asr file reading
        import onnx_asr.utils as utils

        waveform, sample_rate = utils.read_wav_file(audio_path)
        return waveform, sample_rate


def format_time(seconds: float) -> str:
    """Format seconds as MM:SS.mmm.

    Args:
        seconds: Time in seconds

    Returns:
        Formatted time string

    """
    minutes = int(seconds // 60)
    secs = seconds % 60
    return f"{minutes:02d}:{secs:06.3f}"


def combine_diarization_and_asr(
    audio_path: str,
    sortformer_path: str,
    asr_model: str = "nemo-parakeet-tdt-0.6b-v3",
) -> None:
    """Run complete pipeline: diarization + ASR.

    Args:
        audio_path: Path to audio file
        sortformer_path: Path to exported Sortformer ONNX model directory
        asr_model: ASR model name (default: parakeet-tdt-0.6b-v3 multilingual)

    """
    import onnx_asr

    print("=" * 80)
    print("SPEAKER DIARIZATION + ASR DEMO")
    print("=" * 80)

    # Load audio
    print(f"\nLoading audio: {audio_path}")
    waveform, sample_rate = load_audio(audio_path)
    duration = len(waveform) / sample_rate
    print(f"  Duration: {duration:.2f}s")
    print(f"  Sample rate: {sample_rate} Hz")

    # Load Sortformer diarization model
    print(f"\nLoading Sortformer model from: {sortformer_path}")
    diarizer = onnx_asr.load_diarization("sortformer", sortformer_path)

    # Run diarization
    print("\nRunning speaker diarization...")
    diar_result = diarizer.diarize(waveform, sample_rate=sample_rate)
    print(f"  Detected {diar_result.num_speakers} speakers")
    print(f"  Found {len(diar_result.segments)} segments")

    # Load ASR model
    print(f"\nLoading ASR model: {asr_model}")
    asr = onnx_asr.load_model(asr_model)

    # Process each speaker segment
    print("\n" + "=" * 80)
    print("TRANSCRIPT")
    print("=" * 80)

    for i, segment in enumerate(diar_result.segments):
        # Extract audio segment
        start_sample = int(segment.start * sample_rate)
        end_sample = int(segment.end * sample_rate)
        segment_audio = waveform[start_sample:end_sample]

        # Skip very short segments
        if len(segment_audio) < sample_rate * 0.1:  # Less than 0.1 seconds
            continue

        # Run ASR on segment
        try:
            text = asr.recognize(segment_audio, sample_rate=sample_rate)
            text = text.strip()

            # Only print if there's actual text
            if text:
                print(
                    f"[{format_time(segment.start)} - {format_time(segment.end)}] "
                    f"Speaker {segment.speaker}: {text}"
                )
        except Exception as e:
            print(f"  [Warning] Failed to transcribe segment {i}: {e}")
            continue

    print("\n" + "=" * 80)


def diarization_only(audio_path: str, sortformer_path: str) -> None:
    """Run only diarization (no ASR).

    Args:
        audio_path: Path to audio file
        sortformer_path: Path to exported Sortformer ONNX model directory

    """
    import onnx_asr

    print("=" * 80)
    print("SPEAKER DIARIZATION ONLY")
    print("=" * 80)

    # Load audio
    print(f"\nLoading audio: {audio_path}")
    waveform, sample_rate = load_audio(audio_path)
    duration = len(waveform) / sample_rate
    print(f"  Duration: {duration:.2f}s")
    print(f"  Sample rate: {sample_rate} Hz")

    # Load Sortformer diarization model
    print(f"\nLoading Sortformer model from: {sortformer_path}")
    diarizer = onnx_asr.load_diarization("sortformer", sortformer_path)

    # Run diarization
    print("\nRunning speaker diarization...")
    diar_result = diarizer.diarize(waveform, sample_rate=sample_rate)

    print(f"\nDetected {diar_result.num_speakers} speakers")
    print(f"Found {len(diar_result.segments)} segments\n")

    # Print all segments
    print("=" * 80)
    print("DIARIZATION SEGMENTS")
    print("=" * 80)

    for i, segment in enumerate(diar_result.segments):
        duration = segment.end - segment.start
        print(
            f"{i+1:3d}. [{format_time(segment.start)} - {format_time(segment.end)}] "
            f"Speaker {segment.speaker} ({duration:.2f}s)"
        )

    print("\n" + "=" * 80)

    # Print speaker statistics
    print("\nSPEAKER STATISTICS")
    print("=" * 80)

    for speaker_id in range(diar_result.num_speakers):
        speaker_segments = [s for s in diar_result.segments if s.speaker == speaker_id]
        total_time = sum(s.end - s.start for s in speaker_segments)
        print(
            f"Speaker {speaker_id}: {len(speaker_segments)} segments, "
            f"{total_time:.2f}s total ({total_time/duration*100:.1f}%)"
        )

    print("\n" + "=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Demo: Speaker Diarization with Sortformer + ASR with Parakeet"
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to audio file (WAV format)",
    )
    parser.add_argument(
        "--sortformer-path",
        type=str,
        required=True,
        help="Path to exported Sortformer ONNX model directory",
    )
    parser.add_argument(
        "--asr-model",
        type=str,
        default="nemo-parakeet-tdt-0.6b-v3",
        help="ASR model name (default: nemo-parakeet-tdt-0.6b-v3)",
    )
    parser.add_argument(
        "--diarization-only",
        action="store_true",
        help="Run only diarization without ASR",
    )

    args = parser.parse_args()

    # Check if audio file exists
    if not Path(args.audio).exists():
        print(f"Error: Audio file not found: {args.audio}")
        return

    # Check if sortformer model exists
    if not Path(args.sortformer_path).exists():
        print(f"Error: Sortformer model directory not found: {args.sortformer_path}")
        print("\nPlease export the model first:")
        print("  python scripts/export_sortformer.py --model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx")
        return

    # Run demo
    if args.diarization_only:
        diarization_only(args.audio, args.sortformer_path)
    else:
        combine_diarization_and_asr(args.audio, args.sortformer_path, args.asr_model)


if __name__ == "__main__":
    main()
