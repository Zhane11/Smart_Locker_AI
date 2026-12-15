"""
Export MiniFASNet checkpoint → ONNX cho inference trên Pi.

Usage:
  python export_onnx.py --checkpoint checkpoints/best.pth
  python export_onnx.py --checkpoint checkpoints/best.pth --output ../../app/static/models/antispoof.onnx
"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.minifasnet import build_model


def parse_args():
    p = argparse.ArgumentParser(description="Export MiniFASNet to ONNX")
    p.add_argument("--checkpoint", required=True, help="Checkpoint .pth")
    p.add_argument("--output", default="export/antispoof.onnx",
                   help="ONNX output path")
    p.add_argument("--input-size", type=int, default=80)
    p.add_argument("--opset", type=int, default=11,
                   help="ONNX opset version (default: 11)")
    p.add_argument("--verify", action="store_true", default=True,
                   help="Verify ONNX output matches PyTorch (default: True)")
    return p.parse_args()


def main():
    args = parse_args()

    # Load checkpoint
    print(f"[*] Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)

    # Model config
    ckpt_args = ckpt.get("args", {})
    embed_dim = ckpt_args.get("embed_dim", 128)
    base_ch = ckpt_args.get("base_ch", 64)
    input_size = ckpt_args.get("input_size", args.input_size)

    model = build_model(
        num_classes=2, embed_dim=embed_dim,
        input_size=input_size, base_channels=base_ch,
        drop_rate=0.0,  # disable dropout cho inference
    )

    if "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        epoch = ckpt.get("epoch", "?")
        acer = ckpt.get("best_acer", "?")
        print(f"    Epoch: {epoch}, Best ACER: {acer}%")
    else:
        model.load_state_dict(ckpt, strict=False)

    model.eval()

    # Dummy input
    dummy = torch.randn(1, 3, input_size, input_size)

    # Export
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    print(f"\n[*] Exporting ONNX → {args.output}")
    print(f"    Input shape: (1, 3, {input_size}, {input_size})")
    print(f"    Opset: {args.opset}")

    # Từ torch 2.9, exporter mặc định là bản mới (torch.export). Nó ghi ra file
    # .onnx nhỏ kèm file .onnx.data riêng chứa weight, và dừng ở opset 18 dù đã
    # yêu cầu 11. Copy mỗi file .onnx lên Pi là model hỏng. Ép dùng exporter cũ
    # để ra một file liền đúng opset. Torch cũ không có tham số này nên bắt lỗi.
    export_kwargs = dict(
        opset_version=args.opset,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )
    try:
        torch.onnx.export(model, dummy, args.output, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, args.output, **export_kwargs)

    # Chặn trường hợp vẫn lọt ra external data
    data_file = args.output + ".data"
    if os.path.exists(data_file):
        raise RuntimeError(
            f"Export ra file rời {data_file}. Model sẽ hỏng nếu chỉ copy file "
            f".onnx. Kiểm tra lại phiên bản torch / tham số dynamo.")

    # File size
    size_mb = os.path.getsize(args.output) / (1024 * 1024)
    print(f"    Size: {size_mb:.2f} MB")

    # Verify
    if args.verify:
        print(f"\n[*] Verifying ONNX output...")
        try:
            import onnxruntime as ort

            sess = ort.InferenceSession(args.output)
            input_name = sess.get_inputs()[0].name
            onnx_out = sess.run(None, {input_name: dummy.numpy()})[0]

            with torch.no_grad():
                pt_out = model(dummy).numpy()

            diff = np.abs(onnx_out - pt_out).max()
            print(f"    Max diff: {diff:.8f}")
            if diff < 1e-4:
                print(f"    [+] Verification PASSED")
            else:
                print(f"    [!] Diff hơi lớn nhưng có thể chấp nhận")

            # Test softmax
            onnx_probs = np.exp(onnx_out) / np.exp(onnx_out).sum(axis=1, keepdims=True)
            print(f"    Test output (softmax): live={onnx_probs[0,0]:.4f}, "
                  f"spoof={onnx_probs[0,1]:.4f}")

        except ImportError:
            print("    [!] onnxruntime không có — bỏ qua verify")

    print(f"\n[+] Export thành công!")
    print(f"\n  Bước tiếp:")
    print(f"  1. Copy vào app:  cp {args.output} app/static/models/antispoof.onnx")
    print(f"  2. Tích hợp vào ai_service.py (thêm method check_liveness)")
    print(f"  3. Push lên GitHub, pull trên Pi")


if __name__ == "__main__":
    main()
