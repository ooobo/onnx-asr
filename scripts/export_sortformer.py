"""Export NeMo Sortformer model to ONNX format.

This script exports a NeMo Sortformer diarization model to ONNX format.
Sortformer is an end-to-end speaker diarization model based on Transformer encoders.

Usage:
    python export_sortformer.py --model nvidia/diar_sortformer_4spk-v1 --output sortformer-onnx

Requirements:
    pip install nemo_toolkit[asr] torch onnx
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
import torch.nn as nn


def export_sortformer_to_onnx(model_name: str, output_dir: str) -> None:
    """Export Sortformer model to ONNX format.

    Args:
        model_name: Name or path of the pretrained Sortformer model
        output_dir: Directory to save the ONNX model
    """
    try:
        import nemo.collections.asr as nemo_asr
    except ImportError:
        raise ImportError(
            "NeMo toolkit is required for export. Install with: pip install nemo_toolkit[asr]"
        )

    print(f"Loading Sortformer model: {model_name}")
    model = nemo_asr.models.EncDecDiarLabelModel.from_pretrained(model_name)
    model.eval()
    model.freeze()

    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    # Get model configuration
    sample_rate = model._cfg.sample_rate if hasattr(model._cfg, 'sample_rate') else 16000
    num_speakers = model._cfg.max_num_of_spks if hasattr(model._cfg, 'max_num_of_spks') else 4

    print(f"Model config:")
    print(f"  Sample rate: {sample_rate}")
    print(f"  Max speakers: {num_speakers}")
    print(f"  Window length: {model._cfg.diar_window_length if hasattr(model._cfg, 'diar_window_length') else 0.5}s")

    # Export encoder (preprocessor + feature extractor)
    print("\nExporting encoder...")

    # Create a wrapper that combines preprocessor and encoder
    class SortformerEncoder(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.preprocessor = model.preprocessor
            self.encoder = model.encoder

        def forward(self, audio_signal, length):
            # Preprocess audio
            processed_signal, processed_signal_len = self.preprocessor(
                input_signal=audio_signal, length=length
            )
            # Encode
            encoded, encoded_len = self.encoder(audio_signal=processed_signal, length=processed_signal_len)
            return encoded, encoded_len

    encoder_wrapper = SortformerEncoder(model)
    encoder_wrapper.eval()

    # Create dummy input for encoder (batch_size=1, audio_samples)
    # Use 5 seconds of audio as example
    dummy_audio_length = int(5 * sample_rate)
    dummy_audio = torch.randn(1, dummy_audio_length)
    dummy_length = torch.tensor([dummy_audio_length], dtype=torch.int64)

    # Export encoder
    encoder_path = output_path / "encoder.onnx"
    torch.onnx.export(
        encoder_wrapper,
        (dummy_audio, dummy_length),
        encoder_path,
        input_names=["audio_signal", "length"],
        output_names=["encoded", "encoded_len"],
        dynamic_axes={
            "audio_signal": {0: "batch", 1: "time"},
            "length": {0: "batch"},
            "encoded": {0: "batch", 1: "features", 2: "time"},
            "encoded_len": {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Encoder exported to: {encoder_path}")

    # Export decoder (diarization head)
    print("\nExporting decoder...")

    class SortformerDecoder(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.decoder = model.decoder

        def forward(self, encoder_output, length):
            # Decoder expects (B, T, C) format
            # encoder_output is typically (B, C, T) so we transpose
            if encoder_output.dim() == 3:
                encoder_output = encoder_output.transpose(1, 2)

            # Get speaker predictions
            logits, _ = self.decoder(encoder_output=encoder_output, length=length)
            # Apply sigmoid to get probabilities for each speaker
            probs = torch.sigmoid(logits)
            return probs

    decoder_wrapper = SortformerDecoder(model)
    decoder_wrapper.eval()

    # Create dummy encoder output
    # Test with encoder to get real dimensions
    with torch.no_grad():
        test_encoded, test_encoded_len = encoder_wrapper(dummy_audio, dummy_length)

    dummy_encoded = torch.randn_like(test_encoded)
    dummy_encoded_len = test_encoded_len.clone()

    # Export decoder
    decoder_path = output_path / "decoder.onnx"
    torch.onnx.export(
        decoder_wrapper,
        (dummy_encoded, dummy_encoded_len),
        decoder_path,
        input_names=["encoder_output", "length"],
        output_names=["speaker_probs"],
        dynamic_axes={
            "encoder_output": {0: "batch", 1: "features", 2: "time"},
            "length": {0: "batch"},
            "speaker_probs": {0: "batch", 1: "time", 2: "speakers"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"Decoder exported to: {decoder_path}")

    # Verify ONNX models
    print("\nVerifying ONNX models...")
    encoder_model = onnx.load(encoder_path)
    onnx.checker.check_model(encoder_model)
    print("  Encoder: OK")

    decoder_model = onnx.load(decoder_path)
    onnx.checker.check_model(decoder_model)
    print("  Decoder: OK")

    # Save config
    config = {
        "model_type": "sortformer-diarization",
        "sample_rate": sample_rate,
        "max_speakers": num_speakers,
        "window_length": model._cfg.diar_window_length if hasattr(model._cfg, 'diar_window_length') else 0.5,
        "shift_length": model._cfg.diar_shift_length if hasattr(model._cfg, 'diar_shift_length') else 0.25,
        "subsampling_factor": 8,  # Typical for conformer-based models
    }

    import json
    config_path = output_path / "config.json"
    with config_path.open("w") as f:
        json.dump(config, f, indent=2)
    print(f"\nConfig saved to: {config_path}")

    print(f"\n✓ Export completed successfully!")
    print(f"  Output directory: {output_path}")
    print(f"  Files: encoder.onnx, decoder.onnx, config.json")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Export NeMo Sortformer model to ONNX format"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="nvidia/diar_sortformer_4spk-v1",
        help="Model name or path (default: nvidia/diar_sortformer_4spk-v1)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="sortformer-onnx",
        help="Output directory for ONNX models (default: sortformer-onnx)",
    )

    args = parser.parse_args()

    export_sortformer_to_onnx(args.model, args.output)


if __name__ == "__main__":
    main()
