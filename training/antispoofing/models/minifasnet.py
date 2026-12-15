"""
MiniFASNet — Lightweight Face Anti-Spoofing Network.

Kiến trúc gốc: Silent-Face-Anti-Spoofing (Minivision, MIT license).
Adapt cho luận văn Smart Locker AI.

Backbone:
  - MobileNet-style với Inverted Residual Blocks
  - Global Depthwise Convolution (GDW) thay Global Average Pooling
  - ~0.4M parameters — đủ nhẹ cho Raspberry Pi 5

Input:  (B, 3, 80, 80) — face crop BGR normalized [0,1]
Output: (B, 2) — logits [live, spoof]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ────────────────────────────────────────


class ConvBnReLU(nn.Module):
    """Conv2d + BatchNorm + PReLU."""

    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel, stride, padding,
                              groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.PReLU(out_ch)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparable(nn.Module):
    """Depthwise Separable Convolution: DW 3×3 + PW 1×1."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.dw = ConvBnReLU(in_ch, in_ch, 3, stride, 1, groups=in_ch)
        self.pw = ConvBnReLU(in_ch, out_ch, 1, 1, 0)

    def forward(self, x):
        return self.pw(self.dw(x))


class InvertedResidual(nn.Module):
    """MobileNetV2-style Inverted Residual Block.

    Expand → Depthwise 3×3 → Project
    Skip connection khi stride=1 và in_ch == out_ch.
    """

    def __init__(self, in_ch, out_ch, stride=1, expand_ratio=2):
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_skip = (stride == 1 and in_ch == out_ch)

        layers = []
        # Expand (1×1)
        if expand_ratio != 1:
            layers.append(ConvBnReLU(in_ch, mid_ch, 1, 1, 0))
        # Depthwise (3×3)
        layers.append(ConvBnReLU(mid_ch, mid_ch, 3, stride, 1, groups=mid_ch))
        # Project (1×1, linear — no activation)
        layers.append(nn.Conv2d(mid_ch, out_ch, 1, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(out_ch))

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        if self.use_skip:
            out = out + x
        return out


class GDWConv(nn.Module):
    """Global Depthwise Convolution — thay thế Global Average Pooling.

    Khác GAP ở chỗ: học được spatial weights → giữ lại thông tin vị trí
    (quan trọng cho anti-spoofing vì cần nhìn thấy viền/moire pattern ở
    vùng ngoài khuôn mặt).

    kernel_size phải bằng spatial size tại layer đó.
    """

    def __init__(self, in_ch, kernel_size):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, 1, 0,
                            groups=in_ch, bias=False)
        self.bn = nn.BatchNorm2d(in_ch)

    def forward(self, x):
        return self.bn(self.dw(x))


# ── MiniFASNet ─────────────────────────────────────────────


class MiniFASNet(nn.Module):
    """MiniFASNet — lightweight face anti-spoofing classifier.

    Architecture overview:
        Input 80×80
        → Conv 3×3 stride 2 → 40×40
        → 2× InvRes (expand=2) → 40×40
        → InvRes stride 2 → 20×20
        → 3× InvRes → 20×20
        → InvRes stride 2 → 10×10
        → 3× InvRes → 10×10
        → InvRes stride 2 → 5×5
        → 2× InvRes → 5×5
        → Conv 1×1 → embed_dim
        → GDW 5×5 (global depthwise)
        → FC → 2 classes

    ~0.4M params với base=64, embed=128.
    """

    def __init__(self, num_classes=2, embed_dim=128, input_size=80,
                 base_channels=64, drop_rate=0.2):
        super().__init__()
        self.input_size = input_size

        # Channel widths per stage
        c1 = base_channels       # 64
        c2 = base_channels       # 64
        c3 = c1 * 2              # 128
        c4 = c1 * 2              # 128
        c5 = c1 * 2              # 128

        # Stage 1: 80→40
        self.conv1 = ConvBnReLU(3, c1, 3, 2, 1)

        # Stage 2: 40→40 (2 blocks)
        self.stage2 = nn.Sequential(
            InvertedResidual(c1, c2, stride=1, expand_ratio=2),
            InvertedResidual(c2, c2, stride=1, expand_ratio=2),
        )

        # Stage 3: 40→20 (1 downsample + 3 blocks)
        self.stage3 = nn.Sequential(
            InvertedResidual(c2, c3, stride=2, expand_ratio=2),
            InvertedResidual(c3, c3, stride=1, expand_ratio=2),
            InvertedResidual(c3, c3, stride=1, expand_ratio=2),
            InvertedResidual(c3, c3, stride=1, expand_ratio=2),
        )

        # Stage 4: 20→10 (1 downsample + 3 blocks)
        self.stage4 = nn.Sequential(
            InvertedResidual(c3, c4, stride=2, expand_ratio=2),
            InvertedResidual(c4, c4, stride=1, expand_ratio=2),
            InvertedResidual(c4, c4, stride=1, expand_ratio=2),
            InvertedResidual(c4, c4, stride=1, expand_ratio=2),
        )

        # Stage 5: 10→5 (1 downsample + 2 blocks)
        self.stage5 = nn.Sequential(
            InvertedResidual(c4, c5, stride=2, expand_ratio=2),
            InvertedResidual(c5, c5, stride=1, expand_ratio=2),
            InvertedResidual(c5, c5, stride=1, expand_ratio=2),
        )

        # Head: 1×1 conv → GDW → flatten → FC
        # Spatial size at stage5 output: input_size / (2^4) = 80/16 = 5
        gdw_size = input_size // 16

        self.conv_embed = ConvBnReLU(c5, embed_dim, 1, 1, 0)
        self.gdw = GDWConv(embed_dim, gdw_size)
        self.dropout = nn.Dropout(drop_rate)
        self.fc = nn.Linear(embed_dim, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        """Kaiming init cho Conv, Xavier cho FC."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                        nonlinearity="leaky_relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        """
        Args:
            x: (B, 3, 80, 80) — face crop, normalized [0, 1]
        Returns:
            logits: (B, 2) — [live_score, spoof_score]
        """
        x = self.conv1(x)      # 40×40
        x = self.stage2(x)     # 40×40
        x = self.stage3(x)     # 20×20
        x = self.stage4(x)     # 10×10
        x = self.stage5(x)     # 5×5
        x = self.conv_embed(x) # 5×5, embed_dim channels
        x = self.gdw(x)        # 1×1
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    def predict_proba(self, x):
        """Trả xác suất softmax — dùng cho inference."""
        logits = self.forward(x)
        return F.softmax(logits, dim=1)

    def predict_live_score(self, x):
        """Trả live probability (0~1). Dùng cho integration vào ai_service.

        Returns:
            live_prob: (B,) — xác suất là người thật
        """
        probs = self.predict_proba(x)
        return probs[:, 0]  # index 0 = live


# ── Utility ────────────────────────────────────────────────


class FTGenerator(nn.Module):
    """Fourier Spectrum Generator — copy nguyên kiến trúc từ MultiFTNet
    (Silent-Face-Anti-Spoofing, Minivision, MIT license).

    Nhận intermediate feature map từ backbone → sinh predicted Fourier
    spectrum map 1 channel, được supervise bằng MSE với ground-truth FT
    tính từ ảnh input (gray → FFT → shift → log → normalize).

    Vì sao cần: real/fake face khác nhau rõ rệt trong miền tần số ngay cả
    khi nhìn giống nhau trong miền không gian. Moiré (chụp lại màn hình),
    vân mực in, lưới pixel — đều có chữ ký tần số đặc trưng mà CNN spatial
    thuần dễ bỏ sót.

    3 conv 3×3 padding=1 → giữ nguyên spatial dimension.
      Input:  (B, in_channels, H, W)
      Output: (B, 1, H, W)
    """

    def __init__(self, in_channels=128, out_channels=1):
        super().__init__()
        self.ft = nn.Sequential(
            nn.Conv2d(in_channels, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.ft(x)


class MiniFASNetFT(nn.Module):
    """MiniFASNet + Fourier auxiliary branch — tương đương MultiFTNet gốc.

    Training: forward() trả về (logits, ft_map)
    Eval:     forward() chỉ trả về logits (FTGenerator không chạy)

    Feature tap point: sau `stage4` — khớp vị trí tap trong MultiFTNet gốc
    (sau conv_4, trước conv_45). Channels = base_channels * 2 = 128.

    Spatial size của ft_map = input_size // 8:
      input 80  → 10×10  (khớp default ft_size=10 của code gốc Minivision)
      input 112 → 14×14

    Loss (tính trong train.py):
      total = (1 - ft_weight) * CE + ft_weight * MSE(ft_pred, ft_target)
      ft_weight = 0.5 → khớp đúng công thức gốc 0.5*loss_cls + 0.5*loss_fea
    """

    def __init__(self, num_classes=2, embed_dim=128, input_size=80,
                 base_channels=64, drop_rate=0.2):
        super().__init__()
        self.backbone = MiniFASNet(
            num_classes=num_classes,
            embed_dim=embed_dim,
            input_size=input_size,
            base_channels=base_channels,
            drop_rate=drop_rate,
        )
        # stage4 output channels (c4 trong MiniFASNet) = base_channels * 2
        self.FTGenerator = FTGenerator(in_channels=base_channels * 2)
        self.input_size = input_size

    @property
    def ft_size(self):
        """Spatial size của ft_map — dataset dùng để sinh target khớp shape."""
        return self.input_size // 8

    def forward(self, x):
        b = self.backbone
        x = b.conv1(x)       # 80→40   (112→56)
        x = b.stage2(x)      # 40      (56)
        x = b.stage3(x)      # 40→20   (56→28)
        x = b.stage4(x)      # 20→10   (28→14)  ← TAP POINT (128 channels)

        feat = x             # giữ lại cho FTGenerator

        x = b.stage5(x)      # 10→5    (14→7)
        x = b.conv_embed(x)
        x = b.gdw(x)
        x = x.view(x.size(0), -1)
        x = b.dropout(x)
        logits = b.fc(x)

        if self.training:
            return logits, self.FTGenerator(feat)
        return logits

    def to_inference(self):
        """Trả MiniFASNet thuần (bỏ FTGenerator) — dùng cho export ONNX.
        FTGenerator chỉ cần lúc training, inference không dùng tới."""
        return self.backbone


def count_parameters(model):
    """Đếm tổng số params (trainable + frozen)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def build_model(num_classes=2, embed_dim=128, input_size=80,
                base_channels=64, drop_rate=0.2):
    """Factory function — tiện cho train.py và export_onnx.py."""
    model = MiniFASNet(
        num_classes=num_classes,
        embed_dim=embed_dim,
        input_size=input_size,
        base_channels=base_channels,
        drop_rate=drop_rate,
    )
    total, trainable = count_parameters(model)
    print(f"[MiniFASNet] params: {total:,} total, {trainable:,} trainable")
    print(f"[MiniFASNet] input: ({input_size}×{input_size}), embed: {embed_dim}, "
          f"classes: {num_classes}")
    return model


def build_model_ft(num_classes=2, embed_dim=128, input_size=80,
                   base_channels=64, drop_rate=0.2):
    """Factory cho MiniFASNetFT (MultiFT training với Fourier aux loss)."""
    model = MiniFASNetFT(
        num_classes=num_classes,
        embed_dim=embed_dim,
        input_size=input_size,
        base_channels=base_channels,
        drop_rate=drop_rate,
    )
    total, trainable = count_parameters(model)
    bb_total, _ = count_parameters(model.backbone)
    print(f"[MiniFASNetFT] params: {total:,} total "
          f"({bb_total:,} backbone + {total - bb_total:,} FTGenerator)")
    print(f"[MiniFASNetFT] input: ({input_size}×{input_size}), "
          f"ft_map: ({model.ft_size}×{model.ft_size}), classes: {num_classes}")
    return model


if __name__ == "__main__":
    # Quick sanity check — classification-only
    model = build_model()
    dummy = torch.randn(2, 3, 80, 80)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # (2, 2)
    print(f"Softmax: {F.softmax(out, dim=1)}")

    # Sanity check — MultiFT (verify shape của ft_map khớp ft_size)
    for size in (80, 112):
        m = build_model_ft(input_size=size)
        m.train()
        logits, ft = m(torch.randn(2, 3, size, size))
        expect = size // 8
        assert ft.shape == (2, 1, expect, expect), \
            f"ft shape {ft.shape} != (2,1,{expect},{expect})"
        m.eval()
        assert m(torch.randn(2, 3, size, size)).shape == (2, 2)
        print(f"  [OK] input {size} → logits {tuple(logits.shape)}, "
              f"ft {tuple(ft.shape)}")
