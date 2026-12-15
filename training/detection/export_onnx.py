"""
Export trained RetinaFace model sang ONNX format.

Usage:
    cd training
    python -m detection.export_onnx --checkpoint detection/work_dirs/retinaface_final.pth

Output: detection/export/retinaface_mobile.onnx
"""

import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.onnx

from detection.models import RetinaFace


class _SoftmaxWrapper(nn.Module):
    """RetinaFace.forward() giờ luôn trả cls logits thô (xem models/retinaface.py)
    — thay đổi này giúp train.py tái sử dụng MultiBoxLoss cho cả validate().
    Bọc lại softmax ở đây để file ONNX xuất ra vẫn trả xác suất như trước,
    không phá vỡ hợp đồng output cho code tiêu thụ ONNX (app Flask, test_webcam.py)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        cls, bbox, ldm = self.model(x)
        return F.softmax(cls, dim=-1), bbox, ldm


def export(args):
    device = torch.device("cpu")

    # Load model
    model = RetinaFace()
    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=True)

    # Handle cả 2 format: full checkpoint hoặc state_dict only
    if "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)

    model.eval()
    model = _SoftmaxWrapper(model)
    model.eval()

    # Dummy input
    h, w = args.height, args.width
    dummy = torch.randn(1, 3, h, w)

    # Export
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_name)

    print(f"[Export] Input shape: [1, 3, {h}, {w}]")
    print(f"[Export] Exporting to: {output_path}")

    torch.onnx.export(
        model,
        dummy,
        output_path,
        opset_version=12,
        input_names=["input"],
        output_names=["classifications", "bbox_regressions", "ldm_regressions"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "classifications": {0: "batch"},
            "bbox_regressions": {0: "batch"},
            "ldm_regressions": {0: "batch"},
        },
    )

    # Verify
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    # File size
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[Export] OK! Size: {size_mb:.2f} MB")

    # Count params
    total = sum(p.numel() for p in model.parameters())
    print(f"[Export] Parameters: {total:,}")

    # Test inference speed
    print("[Export] Testing ONNX inference speed...")
    import onnxruntime as ort
    import numpy as np
    import time

    session = ort.InferenceSession(output_path)
    inp = np.random.randn(1, 3, h, w).astype(np.float32)

    # Warmup
    for _ in range(5):
        session.run(None, {"input": inp})

    # Benchmark
    N = 50
    t0 = time.time()
    for _ in range(N):
        session.run(None, {"input": inp})
    elapsed = (time.time() - t0) / N * 1000
    print(f"[Export] ONNX inference: {elapsed:.1f} ms/frame ({1000/elapsed:.1f} FPS)")


def parse_args():
    parser = argparse.ArgumentParser(description="Export RetinaFace to ONNX")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to .pth checkpoint",
    )
    parser.add_argument(
        "--output_dir", type=str, default="detection/export",
    )
    parser.add_argument(
        "--output_name", type=str, default="retinaface_mobile.onnx",
    )
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--width", type=int, default=640)
    return parser.parse_args()


if __name__ == "__main__":
    export(parse_args())
