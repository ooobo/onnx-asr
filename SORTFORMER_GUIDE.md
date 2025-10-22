# Sortformer Speaker Diarization with ONNX-ASR

This guide shows how to use Sortformer speaker diarization in ONNX format with onnx-asr, enabling you to combine speaker diarization with speech recognition (e.g., Parakeet models).

## What is Sortformer?

Sortformer is an end-to-end neural speaker diarization model developed by NVIDIA. It uses a Transformer encoder architecture to directly predict speaker labels from audio, without requiring traditional clustering-based approaches.

**Key Features:**
- End-to-end neural diarization
- Supports up to 4 speakers simultaneously
- Fast inference with ONNX Runtime
- Can be combined with any ASR model in onnx-asr

## Quick Start

### 1. Export Sortformer to ONNX

First, export the NeMo Sortformer model to ONNX format:

```bash
# Install NeMo toolkit (if not already installed)
pip install nemo_toolkit[asr] torch onnx

# Export Sortformer model
python scripts/export_sortformer.py \
    --model nvidia/diar_sortformer_4spk-v1 \
    --output sortformer-onnx
```

This will create a directory `sortformer-onnx/` with:
- `encoder.onnx` - Encoder model (preprocessor + feature extractor)
- `decoder.onnx` - Decoder model (diarization head)
- `config.json` - Model configuration

### 2. Run Diarization Only

Perform speaker diarization without transcription:

```python
import onnx_asr

# Load diarization model
diarizer = onnx_asr.load_diarization("sortformer", "sortformer-onnx")

# Load audio
import soundfile as sf
audio, sample_rate = sf.read("conversation.wav", dtype="float32")

# Run diarization
result = diarizer.diarize(audio, sample_rate=sample_rate)

# Print results
print(f"Detected {result.num_speakers} speakers")
for segment in result.segments:
    print(f"[{segment.start:.2f}s - {segment.end:.2f}s] Speaker {segment.speaker}")
```

### 3. Combine Diarization + ASR

Create a complete "who said what" transcript:

```python
import onnx_asr

# Load models
diarizer = onnx_asr.load_diarization("sortformer", "sortformer-onnx")
asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

# Load audio
import soundfile as sf
audio, sample_rate = sf.read("conversation.wav", dtype="float32")

# Run diarization
diar_result = diarizer.diarize(audio, sample_rate=sample_rate)

# Transcribe each speaker segment
for segment in diar_result.segments:
    start_sample = int(segment.start * sample_rate)
    end_sample = int(segment.end * sample_rate)
    segment_audio = audio[start_sample:end_sample]

    text = asr.recognize(segment_audio, sample_rate=sample_rate)
    print(f"Speaker {segment.speaker}: {text}")
```

### 4. Use the Demo Script

A complete demo script is provided:

```bash
# Diarization only
python examples/demo_sortformer_diarization.py \
    --audio test.wav \
    --sortformer-path sortformer-onnx \
    --diarization-only

# Diarization + ASR
python examples/demo_sortformer_diarization.py \
    --audio test.wav \
    --sortformer-path sortformer-onnx \
    --asr-model nemo-parakeet-tdt-0.6b-v3
```

## API Reference

### Loading Diarization Model

```python
diarizer = onnx_asr.load_diarization(
    model="sortformer",           # Model type
    path="sortformer-onnx",       # Path to model directory
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],  # Optional
)
```

### Diarization Result

```python
@dataclass
class DiarizationSegment:
    start: float      # Start time in seconds
    end: float        # End time in seconds
    speaker: int      # Speaker ID (0, 1, 2, ...)

@dataclass
class DiarizationResult:
    segments: list[DiarizationSegment]  # List of speaker segments
    num_speakers: int                    # Number of speakers detected
```

### Methods

```python
# Diarize single audio file
result = diarizer.diarize(waveform, sample_rate=16000)

# Diarize batch of audio files
results = diarizer.diarize_batch(waveforms, waveforms_len, sample_rate=16000)
```

## Advanced Usage

### GPU Acceleration

```python
# Use CUDA for faster inference
diarizer = onnx_asr.load_diarization(
    "sortformer",
    "sortformer-onnx",
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)
```

### Batch Processing

```python
import numpy as np

# Process multiple files in batch
waveforms = np.array([audio1, audio2, audio3])
waveforms_len = np.array([len(audio1), len(audio2), len(audio3)])

results = diarizer.diarize_batch(waveforms, waveforms_len, sample_rate=16000)
```

### Custom Threshold

The speaker activity threshold can be adjusted by modifying the config.json:

```json
{
  "model_type": "sortformer-diarization",
  "sample_rate": 16000,
  "max_speakers": 4,
  "window_length": 0.5,
  "shift_length": 0.25,
  "threshold": 0.5  // Adjust this value (0.0 to 1.0)
}
```

## Exporting Different Sortformer Models

### Standard Sortformer (4 speakers)

```bash
python scripts/export_sortformer.py \
    --model nvidia/diar_sortformer_4spk-v1 \
    --output sortformer-4spk-onnx
```

### Streaming Sortformer (4 speakers, optimized for real-time)

```bash
python scripts/export_sortformer.py \
    --model nvidia/diar_streaming_sortformer_4spk-v2 \
    --output sortformer-streaming-onnx
```

## Troubleshooting

### ImportError: nemo_toolkit

Make sure NeMo is installed for the export script:
```bash
pip install nemo_toolkit[asr]
```

### Model Download Issues

If you have trouble downloading from HuggingFace:
```bash
# Set HF token if needed
export HF_TOKEN=your_token_here

# Or download manually
git lfs install
git clone https://huggingface.co/nvidia/diar_sortformer_4spk-v1
python scripts/export_sortformer.py --model diar_sortformer_4spk-v1 --output sortformer-onnx
```

### CUDA Out of Memory

If you run out of GPU memory:
```python
# Use CPU instead
diarizer = onnx_asr.load_diarization(
    "sortformer",
    "sortformer-onnx",
    providers=["CPUExecutionProvider"]
)
```

## Performance

Sortformer performs well across different hardware:

| Hardware | RTFx (Real-Time Factor) | Notes |
|----------|-------------------------|-------|
| NVIDIA T4 | ~50-100x | GPU acceleration |
| Intel i7 | ~5-10x | CPU only |
| ARM (RPi) | ~1-2x | Lightweight deployment |

Note: RTFx measures how much faster than real-time the model runs. Higher is better.

## Combining with Different ASR Models

Sortformer can be combined with any ASR model in onnx-asr:

```python
# English - Parakeet TDT
asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v2")

# Multilingual - Parakeet TDT
asr = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3")

# Russian - GigaAM
asr = onnx_asr.load_model("gigaam-v2-rnnt")

# Multilingual - Whisper
asr = onnx_asr.load_model("onnx-community/whisper-large-v3-turbo")
```

## Limitations

- Currently supports up to 4 speakers (model limitation)
- Requires manual export (no pre-exported ONNX models on HuggingFace yet)
- Works best with clean audio (some background noise tolerance)
- Overlapping speech may be challenging

## Citation

If you use Sortformer in your research, please cite:

```bibtex
@article{sortformer2024,
  title={Sortformer: A Novel Approach for Permutation-Resolved Speaker Supervision in Speech-to-Text Systems},
  author={Park, Tae Jin and others},
  journal={arXiv preprint arXiv:2409.06656},
  year={2024}
}
```

## References

- [Sortformer Paper](https://arxiv.org/abs/2409.06656)
- [NeMo Diarization Documentation](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/intro.html)
- [NVIDIA Sortformer Blog Post](https://developer.nvidia.com/blog/identify-speakers-in-meetings-calls-and-voice-apps-in-real-time-with-nvidia-streaming-sortformer/)
