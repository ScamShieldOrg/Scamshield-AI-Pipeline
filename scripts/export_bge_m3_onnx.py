"""Export pinned BAAI/bge-m3 to ONNX Runtime dynamic INT8 weights for local CPU serving."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from pipeline.rag import MODEL_NAME, MODEL_REVISION


def export_bge_m3_int8(output_dir: Path, *, max_length: int = 512) -> Path:
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    output_dir.mkdir(parents=True, exist_ok=True)
    int8_path = output_dir / "bge_m3_int8.onnx"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    model = AutoModel.from_pretrained(MODEL_NAME, revision=MODEL_REVISION, trust_remote_code=False).eval()
    tokenizer.save_pretrained(str(output_dir))

    sample = tokenizer(
        ["Cảnh báo tin nhắn giả mạo ngân hàng yêu cầu nhập mã OTP"],
        padding="max_length",
        truncation=True,
        max_length=min(32, max_length),
        return_tensors="pt",
    )

    class _LastHiddenWrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids, attention_mask):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    wrapper = _LastHiddenWrapper(model).eval()
    # Export FP32 (>2 GB with external tensor files) into a temporary directory so no stale FP32 shards remain.
    with tempfile.TemporaryDirectory(prefix="bge_m3_fp32_") as tmp_dir:
        fp32_path = Path(tmp_dir) / "bge_m3_fp32.onnx"
        export_kwargs = dict(
            input_names=["input_ids", "attention_mask"],
            output_names=["last_hidden_state"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "last_hidden_state": {0: "batch", 1: "seq"},
            },
            opset_version=17,
        )
        try:
            torch.onnx.export(
                wrapper,
                (sample["input_ids"], sample["attention_mask"]),
                str(fp32_path),
                dynamo=False,
                **export_kwargs,
            )
        except TypeError:
            torch.onnx.export(
                wrapper,
                (sample["input_ids"], sample["attention_mask"]),
                str(fp32_path),
                **export_kwargs,
            )
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
        )
    return int8_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BAAI/bge-m3 to INT8 ONNX for OnnxBgeM3Embedder.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("models/bge_m3_onnx_int8"),
        help="Target directory for bge_m3_int8.onnx and tokenizer files.",
    )
    args = parser.parse_args()
    out = export_bge_m3_int8(args.output_dir)
    print(f"Exported INT8 BGE-M3 ONNX model to {out}")


if __name__ == "__main__":
    main()
