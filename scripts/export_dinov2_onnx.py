#!/usr/bin/env python3
"""Export DINOv2-small to ONNX. Run once on any machine with torch + transformers.

Usage:
    pip install torch transformers onnxscript
    python scripts/export_dinov2_onnx.py --output models/dinov2_small.onnx
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="models/dinov2_small.onnx")
    parser.add_argument("--model", default="facebook/dinov2-small")
    args = parser.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    model = AutoModel.from_pretrained(args.model)
    model.eval()

    dummy = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model,
        (dummy,),
        str(out),
        input_names=["pixel_values"],
        output_names=["last_hidden_state", "pooler_output"],
        dynamic_axes={"pixel_values": {0: "batch"}},
        opset_version=18,
        dynamo=False,
    )
    size_mb = out.stat().st_size / 1e6
    print(f"Exported to {out} ({size_mb:.1f} MB)")
    if size_mb < 50:
        print("WARNING: file seems too small — weights may not be embedded")


if __name__ == "__main__":
    main()
