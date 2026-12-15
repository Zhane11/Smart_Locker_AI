"""
RetinaFace — Pure PyTorch implementation
Lightweight face detection with MobileNetV1-0.25 backbone.

Architecture:
    MobileNetV1-0.25 → FPN (3 levels, stride 8/16/32) → SSH context → 3 heads

Output per anchor:
    - Classification: 2 (face / background)
    - BBox regression: 4 (dx, dy, dw, dh)
    - Landmark regression: 10 (5 landmarks × 2 coords)

References:
    Deng et al., "RetinaFace: Single-shot Multi-level Face Localisation
    in the Wild", CVPR 2020.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building blocks ──────────────────────────────────────────


def conv_bn(inp, oup, stride=1, leaky=0.0):
    """Conv 3×3 + BN + LeakyReLU."""
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


def conv_bn_no_relu(inp, oup, stride=1):
    """Conv 3×3 + BN (no activation — dùng trước concat+ReLU trong SSH)."""
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
    )


def conv_dw(inp, oup, stride, leaky=0.1):
    """Depthwise Separable Conv: DW 3×3 + PW 1×1."""
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True),
    )


# ── Backbone ─────────────────────────────────────────────────


class MobileNetV1_025(nn.Module):
    """MobileNetV1, width multiplier = 0.25.

    Trả về 3 feature maps:
        stage1 — stride  8, 64 channels
        stage2 — stride 16, 128 channels
        stage3 — stride 32, 256 channels
    """

    def __init__(self):
        super().__init__()
        self.stage1 = nn.Sequential(
            conv_bn(3, 8, 2, leaky=0.1),      # /2
            conv_dw(8, 16, 1),
            conv_dw(16, 32, 2),                # /4
            conv_dw(32, 32, 1),
            conv_dw(32, 64, 2),                # /8
            conv_dw(64, 64, 1),
        )
        self.stage2 = nn.Sequential(
            conv_dw(64, 128, 2),               # /16
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
            conv_dw(128, 128, 1),
        )
        self.stage3 = nn.Sequential(
            conv_dw(128, 256, 2),              # /32
            conv_dw(256, 256, 1),
        )

    def forward(self, x):
        c3 = self.stage1(x)   # stride  8,  64 ch
        c4 = self.stage2(c3)  # stride 16, 128 ch
        c5 = self.stage3(c4)  # stride 32, 256 ch
        return [c3, c4, c5]


# ── Feature Pyramid Network ─────────────────────────────────


class FPN(nn.Module):
    """Top-down FPN: lateral 1×1 conv → upsample + add → smooth 3×3 conv."""

    def __init__(self, in_channels_list, out_channel):
        super().__init__()
        self.lateral = nn.ModuleList([
            nn.Conv2d(c, out_channel, 1) for c in in_channels_list
        ])
        self.smooth = nn.ModuleList([
            nn.Conv2d(out_channel, out_channel, 3, padding=1)
            for _ in in_channels_list
        ])

    def forward(self, inputs):
        # inputs: [c3, c4, c5] — low-to-high stride
        laterals = [l(f) for l, f in zip(self.lateral, inputs)]

        # Top-down merge (c5 → c4 → c3)
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] += F.interpolate(
                laterals[i], size=laterals[i - 1].shape[2:], mode="nearest"
            )

        return [s(l) for s, l in zip(self.smooth, laterals)]


# ── SSH Context Module ───────────────────────────────────────


class SSH(nn.Module):
    """Single Stage Headless context module.

    3 parallel branches với receptive field 3×3, 5×5, 7×7:
        - conv3x3 → out_ch // 2
        - conv3x3 → conv3x3 → out_ch // 4  (effective 5×5)
        - conv3x3 → conv3x3 → conv3x3 → out_ch // 4  (effective 7×7)
    Output = concat → ReLU.
    """

    def __init__(self, in_channel, out_channel):
        super().__init__()
        assert out_channel % 4 == 0

        # 3×3 branch
        self.conv3 = conv_bn_no_relu(in_channel, out_channel // 2)

        # 5×5 branch (two 3×3)
        self.conv5_1 = conv_bn(in_channel, out_channel // 4)
        self.conv5_2 = conv_bn_no_relu(out_channel // 4, out_channel // 4)

        # 7×7 branch (three 3×3)
        self.conv7_1 = conv_bn(in_channel, out_channel // 4)
        self.conv7_2 = conv_bn(out_channel // 4, out_channel // 4)
        self.conv7_3 = conv_bn_no_relu(out_channel // 4, out_channel // 4)

    def forward(self, x):
        out3 = self.conv3(x)
        out5 = self.conv5_2(self.conv5_1(x))
        out7 = self.conv7_3(self.conv7_2(self.conv7_1(x)))
        return F.relu(torch.cat([out3, out5, out7], dim=1), inplace=True)


# ── Prediction heads ────────────────────────────────────────


class ClassHead(nn.Module):
    """Face / background classification per anchor."""

    def __init__(self, in_ch=64, num_anchors=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_anchors * 2, 1)

    def forward(self, x):
        out = self.conv(x).permute(0, 2, 3, 1).contiguous()
        return out.view(out.size(0), -1, 2)


class BboxHead(nn.Module):
    """Bounding-box regression per anchor (dx, dy, dw, dh)."""

    def __init__(self, in_ch=64, num_anchors=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_anchors * 4, 1)

    def forward(self, x):
        out = self.conv(x).permute(0, 2, 3, 1).contiguous()
        return out.view(out.size(0), -1, 4)


class LandmarkHead(nn.Module):
    """5-point landmark regression per anchor (10 values)."""

    def __init__(self, in_ch=64, num_anchors=2):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_anchors * 10, 1)

    def forward(self, x):
        out = self.conv(x).permute(0, 2, 3, 1).contiguous()
        return out.view(out.size(0), -1, 10)


# ── RetinaFace ───────────────────────────────────────────────


class RetinaFace(nn.Module):
    """RetinaFace face detector (MobileNetV1-0.25).

    3 feature levels, 2 anchors mỗi level → 6 anchors tổng cộng per location.

    Output (cả train lẫn eval): (cls_logits, bbox_reg, landmark_reg) — logits
    thô, KHÔNG softmax. Áp dụng F.softmax(cls, dim=-1) ở phía script inference
    khi cần xác suất — tách biệt để validate() trong train.py có thể tái sử
    dụng MultiBoxLoss (cross_entropy cần logits) ở cả 2 mode train/eval.
    """

    def __init__(self, cfg=None):
        super().__init__()
        if cfg is None:
            cfg = {
                "in_channels": [64, 128, 256],
                "out_channel": 64,
                "num_anchors": 2,
            }

        out_ch = cfg["out_channel"]
        n_anchors = cfg["num_anchors"]

        self.backbone = MobileNetV1_025()
        self.fpn = FPN(cfg["in_channels"], out_ch)

        self.ssh = nn.ModuleList([SSH(out_ch, out_ch) for _ in range(3)])
        self.cls_head = nn.ModuleList(
            [ClassHead(out_ch, n_anchors) for _ in range(3)]
        )
        self.bbox_head = nn.ModuleList(
            [BboxHead(out_ch, n_anchors) for _ in range(3)]
        )
        self.ldm_head = nn.ModuleList(
            [LandmarkHead(out_ch, n_anchors) for _ in range(3)]
        )

    def forward(self, x):
        features = self.backbone(x)
        fpn_out = self.fpn(features)
        ssh_out = [self.ssh[i](fpn_out[i]) for i in range(3)]

        cls = torch.cat(
            [self.cls_head[i](f) for i, f in enumerate(ssh_out)], dim=1
        )  # [B, total_anchors, 2]

        bbox = torch.cat(
            [self.bbox_head[i](f) for i, f in enumerate(ssh_out)], dim=1
        )  # [B, total_anchors, 4]

        ldm = torch.cat(
            [self.ldm_head[i](f) for i, f in enumerate(ssh_out)], dim=1
        )  # [B, total_anchors, 10]

        return cls, bbox, ldm
