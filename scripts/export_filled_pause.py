#!/usr/bin/env python3
"""Export classla/wav2vecbert2-filledPause to an 8-bit ONNX file for backend/manual/ear.py.

Run once, in a throw-away environment that has PyTorch (the app itself needs none):

    uv venv --python 3.11 venv && uv pip install --python venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
    uv pip install --python venv/bin/python "transformers==4.57.6" "huggingface_hub<1.0" onnx onnxruntime safetensors numpy
    venv/bin/python scripts/export_filled_pause.py [folder with the downloaded model]

It downloads the model (2.3 GB), writes models/ai/ears/filledpause-w2vbert-int8.onnx (about 0.6 GB) and prints how often the 8-bit
network and the original agree on a test sound.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import Wav2Vec2BertForAudioFrameClassification

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "models" / "ai" / "ears" / "filledpause-w2vbert-int8.onnx"


class Wrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        return self.model(input_features=input_features).logits


def main() -> None:
    # A folder that already holds the model can be given as the first argument (saves the 2.3 GB download).
    src = sys.argv[1] if len(sys.argv) > 1 else snapshot_download("classla/wav2vecbert2-filledPause", allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
    model = Wav2Vec2BertForAudioFrameClassification.from_pretrained(src).eval()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        full = Path(tmp) / "full.onnx"
        sample = torch.randn(1, 500, 160)
        torch.onnx.export(Wrapper(model), (sample,), str(full), input_names=["input_features"], output_names=["logits"],
                          dynamic_axes={"input_features": {1: "frames"}, "logits": {1: "frames"}}, opset_version=17, dynamo=False)
        quantize_dynamic(str(full), str(OUT), weight_type=QuantType.QInt8)
    print("wrote", OUT, f"{OUT.stat().st_size / 1e9:.2f} GB")
    import onnxruntime as ort

    session = ort.InferenceSession(str(OUT), providers=["CPUExecutionProvider"])
    x = torch.randn(1, 700, 160)
    with torch.no_grad():
        ref = torch.softmax(model(input_features=x).logits[0], -1)[:, 1].numpy()
    got = session.run(None, {"input_features": x.numpy()})[0][0]
    got = np.exp(got - got.max(-1, keepdims=True))
    got = (got[:, 1] / got.sum(-1))
    print("agreement on frames:", float(((ref > 0.5) == (got > 0.5)).mean()), "max probability difference:", float(np.abs(ref - got).max()))


if __name__ == "__main__":
    sys.exit(main())
