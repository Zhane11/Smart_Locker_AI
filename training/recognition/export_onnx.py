"""
Export trained MobileFaceNet sang ONNX format.

Usage:
    cd training
    python -m recognition.export_onnx         --checkpoint recognition/checkpoints/run2_m05/best_lfw.pth         --output_name mobilefacenet_run2.onnx

Output: recognition/export/<output_name>, MỘT file liền, opset 12.

torch >= 2.9 mặc định dùng exporter dynamo: ra file .onnx nhỏ kèm file
.onnx.data riêng (chép mỗi .onnx lên Pi là hỏng). Script ép dynamo=False.
"""

import argparse
import os

import torch
import torch.onnx

from recognition.models import MobileFaceNet


def export(args):
    device = torch.device("cpu")

    # Load model
    cfg = {"embedding_dim": args.embedding_dim}
    model = MobileFaceNet(args.embedding_dim)

    state_dict = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model" in state_dict:
        model.load_state_dict(state_dict["model"])
    else:
        model.load_state_dict(state_dict)

    model.eval()

    # Dummy input: 112×112 aligned face
    dummy = torch.randn(1, 3, 112, 112)

    # Export
    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_name)

    print(f"[Export] Input shape: [1, 3, 112, 112]")
    print(f"[Export] Embedding dim: {args.embedding_dim}")
    print(f"[Export] Exporting to: {output_path}")

    torch.onnx.export(
        model,
        dummy,
        output_path,
        opset_version=12,
        dynamo=False,
        input_names=["input"],
        output_names=["embedding"],
        dynamic_axes={
            "input": {0: "batch"},
            "embedding": {0: "batch"},
        },
    )

    # Verify
    import onnx
    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"[Export] OK! Size: {size_mb:.2f} MB")

    total = sum(p.numel() for p in model.parameters())
    print(f"[Export] Parameters: {total:,}")

    # Test inference + verify output
    print("[Export] Testing ONNX inference...")
    import onnxruntime as ort
    import numpy as np
    import time

    session = ort.InferenceSession(output_path)
    inp = np.random.randn(1, 3, 112, 112).astype(np.float32)

    # Check output shape + normalization
    out = session.run(None, {"input": inp})[0]
    with torch.no_grad():
        ref = model(torch.from_numpy(inp)).numpy()
    diff = float(np.abs(out - ref).max())
    print(f"[Export] Lệch tối đa ONNX so với PyTorch: {diff:.2e}")
    if diff > 1e-3:
        raise SystemExit("[Export] ONNX lệch PyTorch quá 1e-3, KHÔNG dùng file này")
    if os.path.exists(output_path + ".data"):
        raise SystemExit("[Export] Có file .onnx.data đi kèm: exporter sai, kiểm dynamo=False")
    norm = np.linalg.norm(out, axis=1)
    print(f"[Export] Output shape: {out.shape} (expected [1, {args.embedding_dim}])")
    print(f"[Export] L2 norm: {norm[0]:.4f} (expected ~1.0)")

    # Benchmark
    for _ in range(5):
        session.run(None, {"input": inp})

    N = 100
    t0 = time.time()
    for _ in range(N):
        session.run(None, {"input": inp})
    elapsed = (time.time() - t0) / N * 1000
    print(f"[Export] ONNX inference: {elapsed:.1f} ms/frame ({1000/elapsed:.1f} FPS)")


def parse_args():
    parser = argparse.ArgumentParser(description="Export MobileFaceNet to ONNX")
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to .pth checkpoint",
    )
    parser.add_argument(
        "--output_dir", type=str, default="recognition/export",
    )
    parser.add_argument(
        "--output_name", type=str, default="mobilefacenet.onnx",
    )
    parser.add_argument(
        "--embedding_dim", type=int, default=128,
    )
    return parser.parse_args()


if __name__ == "__main__":
    export(parse_args())
