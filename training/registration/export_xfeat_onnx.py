"""Export XFeat (phần dò điểm + mô tả thưa) sang ONNX để chạy trên Pi (Pi không có torch).

Chạy bằng venv_train:
    cd training/registration
    ../objects/venv_train/Scripts/python.exe export_xfeat_onnx.py

File ra: models/xfeat/xfeat_sparse.onnx (một file liền, opset 17, H và W động).
Đầu vào: ảnh xám (1, 1, H, W) float32 0..1, H và W chia hết cho 32 (resize ở xfeat_onnx.py).
Đầu ra: mọi điểm qua NMS (chưa cắt top-k):
    keypoints (N, 2) toạ độ x, y trên ảnh đầu vào; scores (N,); descriptors (N, 64) đã chuẩn hoá L2.
Cắt top-k, đổi toạ độ về ảnh gốc và so khớp làm bằng numpy ở xfeat_onnx.py.
Mọi phép tính giữ đúng XFeat.detectAndCompute gốc (cùng NMS 5×5 ngưỡng 0,05, cùng grid_sample);
riêng _unfold2d viết lại bằng reshape (kết quả y hệt) vì Tensor.unfold không export được với kích
thước động.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
XF = HERE / "third_party" / "xfeat"
sys.path.insert(0, str(XF))
try:
    import tqdm  # noqa: F401
except ImportError:
    import types
    sys.modules["tqdm"] = types.ModuleType("tqdm")
from modules.model import XFeatModel  # noqa: E402

OUT = HERE / "models" / "xfeat" / "xfeat_sparse.onnx"
DET_THRESHOLD = 0.05


def unfold8(x):
    b, c, h, w = x.shape
    x = x.reshape(b, c, h // 8, 8, w // 8, 8).permute(0, 1, 3, 5, 2, 4)
    return x.reshape(b, c * 64, h // 8, w // 8)


def sample(feat, pos, h, w, mode):
    """Giống InterpolateSparse2d: pos (1, N, 2) toạ độ ảnh -> (1, N, C)."""
    scale = torch.stack([w - 1, h - 1]).to(pos.dtype)
    grid = (2.0 * (pos / scale) - 1.0).unsqueeze(-2)
    out = F.grid_sample(feat, grid, mode=mode, align_corners=False)
    return out.permute(0, 2, 3, 1).squeeze(-2)


class Sparse(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.pool = nn.MaxPool2d(kernel_size=5, stride=1, padding=2)

    def forward(self, x):
        net = self.net
        shp = torch._shape_as_tensor(x).to(torch.float32)  # giữ H, W động khi trace
        h, w = shp[2], shp[3]
        xi = net.norm(x.mean(dim=1, keepdim=True))
        x1 = net.block1(xi)
        x2 = net.block2(x1 + net.skip1(xi))
        x3 = net.block3(x2)
        x4 = net.block4(x3)
        x5 = net.block5(x4)
        x4 = F.interpolate(x4, (x3.shape[-2], x3.shape[-1]), mode="bilinear")
        x5 = F.interpolate(x5, (x3.shape[-2], x3.shape[-1]), mode="bilinear")
        feats = net.block_fusion(x3 + x4 + x5)
        rel = net.heatmap_head(feats)
        kl = net.keypoint_head(unfold8(xi))
        m1 = F.normalize(feats, dim=1)

        # get_kpts_heatmap
        sc = F.softmax(kl, 1)[:, :64]
        b, _, hh, ww = sc.shape
        heat = sc.permute(0, 2, 3, 1).reshape(b, hh, ww, 8, 8)
        heat = heat.permute(0, 1, 3, 2, 4).reshape(b, 1, hh * 8, ww * 8)

        # NMS
        pos = (heat == self.pool(heat)) & (heat > DET_THRESHOLD)
        yx = torch.nonzero(pos[0, 0])
        kp = yx.flip(-1).to(torch.float32).unsqueeze(0)  # (1, N, 2) x, y

        scores = (sample(heat, kp, h, w, "nearest") * sample(rel, kp, h, w, "bilinear")).squeeze(-1)
        desc = F.normalize(sample(m1, kp, h, w, "bicubic"), dim=-1)
        return kp[0], scores[0], desc[0]


def main():
    net = XFeatModel()
    net.load_state_dict(torch.load(XF / "weights" / "xfeat.pt", map_location="cpu", weights_only=True))
    net.eval()
    model = Sparse(net).eval()
    dummy = torch.rand(1, 1, 320, 480)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), str(OUT), dynamo=False, opset_version=17,
            input_names=["image"], output_names=["keypoints", "scores", "descriptors"],
            dynamic_axes={"image": {2: "H", 3: "W"}, "keypoints": {0: "N"},
                          "scores": {0: "N"}, "descriptors": {0: "N"}},
        )
    print("đã ghi", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
