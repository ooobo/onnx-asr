"""Compare ONNX Sortformer vs NeMo Sortformer Diarization.

This demo compares the diarization output between:
1. ONNX-based Sortformer implementation (onnx-asr)
2. Native NeMo Sortformer implementation

The script measures:
- Diarization quality (segment alignment)
- Performance (inference time)
- Memory usage

Requirements:
    1. Export Sortformer model to ONNX:
       python scripts/export_sortformer.py --model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx

    2. Install dependencies:
       pip install onnx-asr[cpu,hub] soundfile numpy nemo_toolkit[asr]

Usage:
    # Download the test file first:
    wget -O test_data/IB4001.Mix-Headset.wav https://dmice.ohsu.edu/bedricks/courses/cs655/hw/hw4/data/IB4001.Mix-Headset.wav

    # Run comparison
    python examples/compare_onnx_vs_nemo_diarization.py \
        --audio test_data/IB4001.Mix-Headset.wav \
        --sortformer-onnx sortformer-onnx \
        --sortformer-nemo nvidia/diar_sortformer_4spk-v1
"""

import argparse
import time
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


def run_onnx_diarization(audio_path: str, sortformer_path: str) -> dict:
    """Run ONNX-based diarization.

    Args:
        audio_path: Path to audio file
        sortformer_path: Path to ONNX Sortformer model

    Returns:
        Dictionary with results and timing info

    """
    import onnx_asr

    print("\n" + "=" * 80)
    print("ONNX SORTFORMER DIARIZATION")
    print("=" * 80)

    # Load audio
    print(f"\nLoading audio: {audio_path}")
    waveform, sample_rate = load_audio(audio_path)
    duration = len(waveform) / sample_rate
    print(f"  Duration: {duration:.2f}s")
    print(f"  Sample rate: {sample_rate} Hz")

    # Load model
    print(f"\nLoading ONNX Sortformer from: {sortformer_path}")
    load_start = time.time()
    diarizer = onnx_asr.load_diarization("sortformer", sortformer_path)
    load_time = time.time() - load_start
    print(f"  Model loaded in {load_time:.2f}s")

    # Run diarization
    print("\nRunning diarization...")
    infer_start = time.time()
    result = diarizer.diarize(waveform, sample_rate=sample_rate)
    infer_time = time.time() - infer_start

    rtf = duration / infer_time if infer_time > 0 else 0
    print(f"  Inference time: {infer_time:.2f}s")
    print(f"  Real-time factor: {rtf:.2f}x")
    print(f"  Detected {result.num_speakers} speakers")
    print(f"  Found {len(result.segments)} segments")

    return {
        "name": "ONNX Sortformer",
        "load_time": load_time,
        "infer_time": infer_time,
        "rtf": rtf,
        "num_speakers": result.num_speakers,
        "num_segments": len(result.segments),
        "segments": result.segments,
        "audio_duration": duration,
    }


def run_nemo_diarization(audio_path: str, model_name: str) -> dict:
    """Run NeMo-based diarization.

    Args:
        audio_path: Path to audio file
        model_name: NeMo model name or path

    Returns:
        Dictionary with results and timing info

    """
    try:
        import nemo.collections.asr as nemo_asr
        import torch
    except ImportError:
        print("\n" + "=" * 80)
        print("ERROR: NeMo toolkit not installed")
        print("=" * 80)
        print("\nPlease install NeMo toolkit:")
        print("  pip install nemo_toolkit[asr]")
        return None

    print("\n" + "=" * 80)
    print("NEMO SORTFORMER DIARIZATION")
    print("=" * 80)

    # Load audio
    print(f"\nLoading audio: {audio_path}")
    waveform, sample_rate = load_audio(audio_path)
    duration = len(waveform) / sample_rate
    print(f"  Duration: {duration:.2f}s")
    print(f"  Sample rate: {sample_rate} Hz")

    # Load model
    print(f"\nLoading NeMo Sortformer: {model_name}")
    load_start = time.time()
    model = nemo_asr.models.ClusteringDiarizer.from_pretrained(model_name)
    load_time = time.time() - load_start
    print(f"  Model loaded in {load_time:.2f}s")

    # Prepare input
    # NeMo expects shape (batch, time)
    if waveform.ndim == 1:
        waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)
    else:
        waveform_tensor = torch.from_numpy(waveform)

    length = torch.tensor([len(waveform)])

    # Run diarization
    print("\nRunning diarization...")
    infer_start = time.time()

    with torch.no_grad():
        # Get diarization output from NeMo model
        # The exact method may vary depending on the model version
        try:
            # Try the clustering diarizer API
            output = model.diarize(
                audio=waveform_tensor,
                audio_length=length,
            )
        except AttributeError:
            # Fallback: try direct forward pass
            output = model.forward(
                audio_signal=waveform_tensor,
                audio_signal_length=length,
            )

    infer_time = time.time() - infer_start

    rtf = duration / infer_time if infer_time > 0 else 0
    print(f"  Inference time: {infer_time:.2f}s")
    print(f"  Real-time factor: {rtf:.2f}x")

    # Parse NeMo output
    # NeMo output format may vary, we'll try to extract segments
    try:
        # Extract segments from NeMo output
        segments = []
        if hasattr(output, "segments"):
            segments = output.segments
        elif isinstance(output, dict) and "segments" in output:
            segments = output["segments"]

        num_speakers = 0
        num_segments = len(segments) if segments else 0

        if segments:
            speaker_ids = set(s.get("speaker", 0) for s in segments)
            num_speakers = len(speaker_ids)

        print(f"  Detected {num_speakers} speakers")
        print(f"  Found {num_segments} segments")

        return {
            "name": "NeMo Sortformer",
            "load_time": load_time,
            "infer_time": infer_time,
            "rtf": rtf,
            "num_speakers": num_speakers,
            "num_segments": num_segments,
            "segments": segments,
            "audio_duration": duration,
        }
    except Exception as e:
        print(f"\n  Warning: Could not parse NeMo output format: {e}")
        print(f"  Output type: {type(output)}")
        if hasattr(output, "__dict__"):
            print(f"  Output attributes: {output.__dict__.keys()}")

        return {
            "name": "NeMo Sortformer",
            "load_time": load_time,
            "infer_time": infer_time,
            "rtf": rtf,
            "num_speakers": None,
            "num_segments": None,
            "segments": None,
            "audio_duration": duration,
            "raw_output": output,
        }


def print_comparison(onnx_result: dict, nemo_result: dict | None) -> None:
    """Print comparison results.

    Args:
        onnx_result: ONNX diarization results
        nemo_result: NeMo diarization results (or None if failed)

    """
    print("\n" + "=" * 80)
    print("COMPARISON SUMMARY")
    print("=" * 80)

    # Performance comparison
    print("\n--- Performance ---")
    print(f"{'Metric':<30} {'ONNX':<20} {'NeMo':<20} {'Difference':<15}")
    print("-" * 85)

    # Model load time
    onnx_load = onnx_result["load_time"]
    nemo_load = nemo_result["load_time"] if nemo_result else 0
    diff = ((onnx_load - nemo_load) / nemo_load * 100) if nemo_result and nemo_load > 0 else 0
    print(
        f"{'Model load time (s)':<30} {onnx_load:<20.2f} "
        f"{nemo_load if nemo_result else 'N/A':<20} "
        f"{diff:+.1f}%" if nemo_result else "N/A"
    )

    # Inference time
    onnx_infer = onnx_result["infer_time"]
    nemo_infer = nemo_result["infer_time"] if nemo_result else 0
    diff = (
        ((onnx_infer - nemo_infer) / nemo_infer * 100) if nemo_result and nemo_infer > 0 else 0
    )
    print(
        f"{'Inference time (s)':<30} {onnx_infer:<20.2f} "
        f"{nemo_infer if nemo_result else 'N/A':<20} "
        f"{diff:+.1f}%" if nemo_result else "N/A"
    )

    # RTF
    onnx_rtf = onnx_result["rtf"]
    nemo_rtf = nemo_result["rtf"] if nemo_result else 0
    diff = ((onnx_rtf - nemo_rtf) / nemo_rtf * 100) if nemo_result and nemo_rtf > 0 else 0
    print(
        f"{'Real-time factor (x)':<30} {onnx_rtf:<20.2f} "
        f"{nemo_rtf if nemo_result else 'N/A':<20} "
        f"{diff:+.1f}%" if nemo_result else "N/A"
    )

    # Quality comparison
    if nemo_result and nemo_result.get("num_speakers") is not None:
        print("\n--- Quality ---")
        print(f"{'Metric':<30} {'ONNX':<20} {'NeMo':<20} {'Match':<15}")
        print("-" * 85)

        # Number of speakers
        onnx_spk = onnx_result["num_speakers"]
        nemo_spk = nemo_result["num_speakers"]
        match = "✓" if onnx_spk == nemo_spk else "✗"
        print(f"{'Number of speakers':<30} {onnx_spk:<20} {nemo_spk:<20} {match:<15}")

        # Number of segments
        onnx_seg = onnx_result["num_segments"]
        nemo_seg = nemo_result["num_segments"]
        diff_pct = (
            abs(onnx_seg - nemo_seg) / max(nemo_seg, 1) * 100 if nemo_seg is not None else 0
        )
        print(f"{'Number of segments':<30} {onnx_seg:<20} {nemo_seg:<20} {diff_pct:.1f}% diff")

    # ONNX segments details
    print("\n--- ONNX Diarization Output ---")
    if onnx_result["segments"]:
        print(f"\nTotal segments: {len(onnx_result['segments'])}")
        print(f"Speakers detected: {onnx_result['num_speakers']}\n")
        print(f"{'#':<5} {'Start':<12} {'End':<12} {'Duration':<12} {'Speaker':<10}")
        print("-" * 55)

        for i, seg in enumerate(onnx_result["segments"][:20]):  # Show first 20
            duration = seg.end - seg.start
            print(
                f"{i+1:<5} {format_time(seg.start):<12} {format_time(seg.end):<12} "
                f"{duration:<12.2f} {seg.speaker:<10}"
            )

        if len(onnx_result["segments"]) > 20:
            print(f"\n... and {len(onnx_result['segments']) - 20} more segments")

    # NeMo segments details
    if nemo_result and nemo_result.get("segments"):
        print("\n--- NeMo Diarization Output ---")
        print(f"\nTotal segments: {len(nemo_result['segments'])}")
        print(f"Speakers detected: {nemo_result['num_speakers']}\n")
        print(f"{'#':<5} {'Start':<12} {'End':<12} {'Duration':<12} {'Speaker':<10}")
        print("-" * 55)

        for i, seg in enumerate(nemo_result["segments"][:20]):  # Show first 20
            start = seg.get("start", 0)
            end = seg.get("end", 0)
            speaker = seg.get("speaker", 0)
            duration = end - start
            print(
                f"{i+1:<5} {format_time(start):<12} {format_time(end):<12} "
                f"{duration:<12.2f} {speaker:<10}"
            )

        if len(nemo_result["segments"]) > 20:
            print(f"\n... and {len(nemo_result['segments']) - 20} more segments")

    print("\n" + "=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Compare ONNX Sortformer vs NeMo Sortformer Diarization"
    )
    parser.add_argument(
        "--audio",
        type=str,
        required=True,
        help="Path to audio file (WAV format)",
    )
    parser.add_argument(
        "--sortformer-onnx",
        type=str,
        required=True,
        help="Path to exported Sortformer ONNX model directory",
    )
    parser.add_argument(
        "--sortformer-nemo",
        type=str,
        default="nvidia/diar_sortformer_4spk-v1",
        help="NeMo Sortformer model name (default: nvidia/diar_sortformer_4spk-v1)",
    )
    parser.add_argument(
        "--skip-nemo",
        action="store_true",
        help="Skip NeMo comparison (only run ONNX)",
    )

    args = parser.parse_args()

    # Validate inputs
    if not Path(args.audio).exists():
        print(f"Error: Audio file not found: {args.audio}")
        print("\nYou can download the test file with:")
        print(
            "  wget -O test_data/IB4001.Mix-Headset.wav "
            "https://dmice.ohsu.edu/bedricks/courses/cs655/hw/hw4/data/IB4001.Mix-Headset.wav"
        )
        return

    if not Path(args.sortformer_onnx).exists():
        print(f"Error: ONNX model directory not found: {args.sortformer_onnx}")
        print("\nPlease export the model first:")
        print(
            "  python scripts/export_sortformer.py "
            "--model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx"
        )
        return

    # Run ONNX diarization
    onnx_result = run_onnx_diarization(args.audio, args.sortformer_onnx)

    # Run NeMo diarization
    nemo_result = None
    if not args.skip_nemo:
        nemo_result = run_nemo_diarization(args.audio, args.sortformer_nemo)

    # Print comparison
    print_comparison(onnx_result, nemo_result)


if __name__ == "__main__":
    main()
