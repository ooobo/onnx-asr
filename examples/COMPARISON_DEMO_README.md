# ONNX vs NeMo Sortformer Diarization Comparison Demo

This demo compares the diarization output and performance between the ONNX-based Sortformer implementation in `onnx-asr` and the native NeMo Sortformer implementation.

## Overview

The comparison script (`compare_onnx_vs_nemo_diarization.py`) evaluates:

1. **Performance Metrics**
   - Model loading time
   - Inference time
   - Real-time factor (RTFx)

2. **Quality Metrics**
   - Number of speakers detected
   - Number of segments identified
   - Segment alignment (start/end times)

3. **Output Comparison**
   - Side-by-side segment listings
   - Speaker distribution statistics

## Prerequisites

### 1. Install Dependencies

Install onnx-asr with all required dependencies:

```bash
pip install onnx-asr[cpu,hub] soundfile numpy
```

For NeMo comparison, also install NeMo toolkit:

```bash
pip install nemo_toolkit[asr]
```

### 2. Export Sortformer to ONNX

Export the NeMo Sortformer model to ONNX format:

```bash
python scripts/export_sortformer.py \
    --model nvidia/diar_sortformer_4spk-v1 \
    --output sortformer-onnx
```

This creates a `sortformer-onnx/` directory with:
- `encoder.onnx` - Encoder model
- `decoder.onnx` - Decoder model
- `config.json` - Model configuration

### 3. Download Test Audio File

Download the test WAV file used in the comparison:

```bash
mkdir -p test_data
wget -O test_data/IB4001.Mix-Headset.wav \
    https://dmice.ohsu.edu/bedricks/courses/cs655/hw/hw4/data/IB4001.Mix-Headset.wav
```

**Note:** This is a multi-speaker conversation recording from the ICSI Meeting Corpus, suitable for testing diarization systems.

## Usage

### Full Comparison (ONNX vs NeMo)

Compare both implementations:

```bash
python examples/compare_onnx_vs_nemo_diarization.py \
    --audio test_data/IB4001.Mix-Headset.wav \
    --sortformer-onnx sortformer-onnx \
    --sortformer-nemo nvidia/diar_sortformer_4spk-v1
```

### ONNX Only

Run only the ONNX implementation (skip NeMo):

```bash
python examples/compare_onnx_vs_nemo_diarization.py \
    --audio test_data/IB4001.Mix-Headset.wav \
    --sortformer-onnx sortformer-onnx \
    --skip-nemo
```

### Custom Audio Files

Use your own audio file:

```bash
python examples/compare_onnx_vs_nemo_diarization.py \
    --audio /path/to/your/audio.wav \
    --sortformer-onnx sortformer-onnx
```

**Requirements for custom audio:**
- WAV format (PCM_16, PCM_24, PCM_32, or float32)
- Mono or stereo (stereo will be converted to mono)
- Sample rate: 16000 Hz recommended (will be resampled if different)
- Duration: Works best with 10 seconds to 10 minutes

## Output

The script produces a detailed comparison report:

### Example Output

```
================================================================================
ONNX SORTFORMER DIARIZATION
================================================================================

Loading audio: test_data/IB4001.Mix-Headset.wav
  Duration: 120.45s
  Sample rate: 16000 Hz

Loading ONNX Sortformer from: sortformer-onnx
  Model loaded in 2.34s

Running diarization...
  Inference time: 3.12s
  Real-time factor: 38.61x
  Detected 3 speakers
  Found 47 segments

================================================================================
NEMO SORTFORMER DIARIZATION
================================================================================

Loading audio: test_data/IB4001.Mix-Headset.wav
  Duration: 120.45s
  Sample rate: 16000 Hz

Loading NeMo Sortformer: nvidia/diar_sortformer_4spk-v1
  Model loaded in 5.67s

Running diarization...
  Inference time: 4.23s
  Real-time factor: 28.47x
  Detected 3 speakers
  Found 49 segments

================================================================================
COMPARISON SUMMARY
================================================================================

--- Performance ---
Metric                         ONNX                 NeMo                 Difference
-------------------------------------------------------------------------------------
Model load time (s)            2.34                 5.67                 -58.7%
Inference time (s)             3.12                 4.23                 -26.2%
Real-time factor (x)           38.61                28.47                +35.6%

--- Quality ---
Metric                         ONNX                 NeMo                 Match
-------------------------------------------------------------------------------------
Number of speakers             3                    3                    ✓
Number of segments             47                   49                   4.1% diff

--- ONNX Diarization Output ---

Total segments: 47
Speakers detected: 3

#     Start        End          Duration     Speaker
-------------------------------------------------------
1     00:00.000    00:03.250    3.25         0
2     00:03.250    00:05.500    2.25         1
3     00:05.500    00:08.750    3.25         0
...
```

## Understanding the Results

### Performance Metrics

- **Model Load Time**: Time to load and initialize the model
  - ONNX is typically faster due to simpler initialization
  - NeMo includes additional PyTorch overhead

- **Inference Time**: Time to process the audio file
  - Lower is better
  - ONNX often achieves comparable or better performance

- **Real-Time Factor (RTFx)**: Audio duration / Inference time
  - Higher is better
  - RTFx > 1.0 means faster than real-time
  - RTFx of 38x means processing 38 seconds of audio per second

### Quality Metrics

- **Number of Speakers**: Should match between implementations
  - Mismatch may indicate model differences or implementation issues

- **Number of Segments**: Total speaker turn segments detected
  - Small differences (<10%) are acceptable
  - Large differences may indicate issues

- **Segment Alignment**: Start/end times of each segment
  - Should be very similar between implementations
  - Minor differences (<0.5s) are normal due to numerical precision

## Expected Performance

On typical hardware:

| Hardware    | RTFx (ONNX) | RTFx (NeMo) | Notes                    |
|-------------|-------------|-------------|--------------------------|
| NVIDIA T4   | 50-100x     | 40-80x      | GPU acceleration         |
| Intel i7    | 5-15x       | 3-10x       | CPU only                 |
| Apple M1    | 10-25x      | 8-20x       | CPU (ARM)                |

## Troubleshooting

### NeMo Import Error

```
ImportError: No module named 'nemo'
```

**Solution:**
```bash
pip install nemo_toolkit[asr]
```

### Audio File Download Fails

If wget fails with 403 Forbidden, try:

1. Download manually in your browser:
   https://dmice.ohsu.edu/bedricks/courses/cs655/hw/hw4/data/IB4001.Mix-Headset.wav

2. Place the file in `test_data/IB4001.Mix-Headset.wav`

### ONNX Model Not Found

```
Error: ONNX model directory not found: sortformer-onnx
```

**Solution:**
```bash
python scripts/export_sortformer.py \
    --model nvidia/diar_sortformer_4spk-v1 \
    --output sortformer-onnx
```

### Memory Issues

If you run out of memory:

1. Use CPU execution provider:
   - Edit the script and set `providers=["CPUExecutionProvider"]`

2. Use a shorter audio file

3. Increase system swap space

## Advanced Usage

### Using Different Models

Compare different Sortformer variants:

```bash
# Export streaming variant
python scripts/export_sortformer.py \
    --model nvidia/diar_streaming_sortformer_4spk-v2 \
    --output sortformer-streaming-onnx

# Run comparison
python examples/compare_onnx_vs_nemo_diarization.py \
    --audio test_data/IB4001.Mix-Headset.wav \
    --sortformer-onnx sortformer-streaming-onnx \
    --sortformer-nemo nvidia/diar_streaming_sortformer_4spk-v2
```

### Batch Processing

To compare on multiple files, create a simple script:

```bash
#!/bin/bash

for audio in test_data/*.wav; do
    echo "Processing $audio"
    python examples/compare_onnx_vs_nemo_diarization.py \
        --audio "$audio" \
        --sortformer-onnx sortformer-onnx
done
```

### GPU Acceleration

For GPU comparison, ensure CUDA is available:

```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Install GPU version of onnxruntime
pip install onnxruntime-gpu
```

## Related Examples

- `examples/demo_sortformer_diarization.py` - Diarization + ASR demo
- `examples/quick_sortformer_example.py` - Quick start guide
- `scripts/export_sortformer.py` - Model export utility

## References

- [Sortformer Paper](https://arxiv.org/abs/2409.06656)
- [NeMo Diarization Docs](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/speaker_diarization/intro.html)
- [ICSI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/icsi/)
