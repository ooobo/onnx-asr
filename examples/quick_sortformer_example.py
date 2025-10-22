"""Quick example: Sortformer diarization + Parakeet ASR.

This is a minimal example showing how to combine speaker diarization with ASR.

Prerequisites:
    1. Export Sortformer model:
       python scripts/export_sortformer.py --model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx

    2. Install onnx-asr:
       pip install onnx-asr[cpu,hub]

Usage:
    python examples/quick_sortformer_example.py
"""

import numpy as np

import onnx_asr


def create_dummy_audio():
    """Create dummy multi-speaker audio for testing.

    Returns:
        Tuple of (waveform, sample_rate)

    """
    # Create 10 seconds of dummy audio at 16kHz
    sample_rate = 16000
    duration = 10.0
    samples = int(duration * sample_rate)

    # Simple sine wave as dummy audio
    t = np.linspace(0, duration, samples, dtype=np.float32)
    waveform = 0.3 * np.sin(2 * np.pi * 440 * t)  # 440 Hz tone

    return waveform, sample_rate


def main():
    """Run quick example."""
    print("=" * 80)
    print("QUICK SORTFORMER + PARAKEET EXAMPLE")
    print("=" * 80)

    # Create dummy audio (replace with actual audio file)
    print("\n1. Creating dummy audio...")
    waveform, sample_rate = create_dummy_audio()
    print(f"   Duration: {len(waveform) / sample_rate:.1f}s")

    # Or load from file:
    # import soundfile as sf
    # waveform, sample_rate = sf.read("conversation.wav", dtype="float32")

    # Load diarization model
    print("\n2. Loading Sortformer diarization model...")
    print("   (Make sure you've exported it first!)")
    try:
        diarizer = onnx_asr.load_diarization("sortformer", "sortformer-onnx")
        print("   ✓ Model loaded")
    except Exception as e:
        print(f"   ✗ Failed to load model: {e}")
        print("\n   Please export the model first:")
        print("   python scripts/export_sortformer.py --model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx")
        return

    # Run diarization
    print("\n3. Running speaker diarization...")
    diar_result = diarizer.diarize(waveform, sample_rate=sample_rate)
    print(f"   ✓ Detected {diar_result.num_speakers} speakers")
    print(f"   ✓ Found {len(diar_result.segments)} segments")

    # Print segments
    print("\n4. Diarization segments:")
    for i, seg in enumerate(diar_result.segments[:10]):  # Show first 10
        print(f"   [{seg.start:6.2f}s - {seg.end:6.2f}s] Speaker {seg.speaker}")
    if len(diar_result.segments) > 10:
        print(f"   ... and {len(diar_result.segments) - 10} more segments")

    # Load ASR model
    print("\n5. Loading Parakeet ASR model...")
    print("   (This will download ~600MB on first run)")
    try:
        asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")
        print("   ✓ Model loaded")
    except Exception as e:
        print(f"   ✗ Failed to load ASR model: {e}")
        return

    # Transcribe each speaker segment
    print("\n6. Transcribing speaker segments...")
    for i, segment in enumerate(diar_result.segments[:3]):  # Transcribe first 3
        start_sample = int(segment.start * sample_rate)
        end_sample = int(segment.end * sample_rate)
        segment_audio = waveform[start_sample:end_sample]

        if len(segment_audio) < sample_rate * 0.1:  # Skip very short segments
            continue

        try:
            text = asr.recognize(segment_audio, sample_rate=sample_rate)
            print(f"   Speaker {segment.speaker}: {text}")
        except Exception as e:
            print(f"   Speaker {segment.speaker}: [Error: {e}]")

    print("\n" + "=" * 80)
    print("DONE!")
    print("=" * 80)
    print("\nFor a more complete example, run:")
    print("  python examples/demo_sortformer_diarization.py --audio test.wav --sortformer-path sortformer-onnx")


if __name__ == "__main__":
    main()
