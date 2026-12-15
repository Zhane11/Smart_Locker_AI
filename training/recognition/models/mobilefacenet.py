"""
MobileFaceNet — lightweight face embedding network.

Input:  112×112 aligned face (RGB)
Output: 128-dim normalized embedding vector

Architecture:
    Conv → GDConv (Global Depthwise Conv) → FC → 128-dim
    Sử dụng inverted residual blocks (MobileNetV2-style).

References:
    Chen et al., "MobileFaceNets: Efficient CNNs for Accurate Real-Time
    Face Verification on Mobile Devices", CCBR 2018.
"""

import torch
import torch.nn as nn


# ── Building blocks ──────────────────────────────────────────


class ConvBN(nn.Module):
    """Conv2d + BN + PReLU."""

    def __init__(self, inp, oup, kernel=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, padding,
                              groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(oup)
        self.prelu = nn.PReLU(oup)

    def forward(self, x):
        return self.prelu(self.bn(self.conv(x)))


class LinearConvBN(nn.Module):
    """Conv2d + BN (no activation) — dùng ở cuối residual block."""

    def __init__(self, inp, oup, kernel=1, stride=1, padding=0, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(inp, oup, kernel, stride, padding,
                              groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(oup)

    def forward(self, x):
        return self.bn(self.conv(x))


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual block.

    expand (1×1) → depthwise (3×3) → project (1×1, linear)
    Skip connection khi stride=1 và inp == oup.
    """

    def __init__(self, inp, oup, stride, expand_ratio):
        super().__init__()
        self.use_shortcut = (stride == 1 and inp == oup)
        hidden = inp * expand_ratio

        layers = []
        if expand_ratio != 1:
            layers.append(ConvBN(inp, hidden, kernel=1, padding=0))
        layers.extend([
            # Depthwise
            ConvBN(hidden, hidden, kernel=3, stride=stride, padding=1,
                   groups=hidden),
            # Pointwise linear
            LinearConvBN(hidden, oup, kernel=1, padding=0),
        ])
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        if self.use_shortcut:
            out = out + x
        return out


# ── MobileFaceNet ────────────────────────────────────────────


class MobileFaceNet(nn.Module):
    """MobileFaceNet — 128-dim face embedding.

    Input:  [B, 3, 112, 112]
    Output: [B, 128] (L2-normalized)

    ~1M parameters — phù hợp cho Pi 5 inference.
    """

    def __init__(self, embedding_dim=128):
        super().__init__()

        # Initial conv: 112×112 → 56×56
        self.conv1 = ConvBN(3, 64, kernel=3, stride=2, padding=1)
        # Depthwise conv
        self.dw_conv1 = ConvBN(64, 64, kernel=3, stride=1, padding=1, groups=64)

        # Bottleneck stages
        # (t=expand_ratio, c=channels, n=repeat, s=stride_of_first)
        #       t   c   n   s
        block_cfg = [
            (2, 64, 5, 2),    # 56×56 → 28×28
            (4, 128, 1, 2),   # 28×28 → 14×14
            (2, 128, 6, 1),   # 14×14
            (4, 128, 1, 2),   # 14×14 → 7×7
            (2, 128, 2, 1),   # 7×7
        ]

        blocks = []
        inp = 64
        for t, c, n, s in block_cfg:
            for i in range(n):
                stride = s if i == 0 else 1
                blocks.append(InvertedResidual(inp, c, stride, t))
                inp = c
        self.blocks = nn.Sequential(*blocks)

        # Final conv: 1×1 conv → expand channels
        self.conv2 = ConvBN(128, 512, kernel=1, padding=0)

        # Global Depthwise Conv (GDConv): 7×7 → 1×1
        # Thay cho global average pooling — giữ spatial info tốt hơn
        self.gd_conv = LinearConvBN(512, 512, kernel=7, stride=1, padding=0,
                                    groups=512)

        # Final FC → embedding
        self.fc = nn.Linear(512, embedding_dim, bias=False)
        self.bn_fc = nn.BatchNorm1d(embedding_dim)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out",
                                       nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        """
        Args:
            x: [B, 3, 112, 112] — aligned face image
        Returns:
            [B, embedding_dim] — L2-normalized embedding
        """
        x = self.conv1(x)       # [B, 64, 56, 56]
        x = self.dw_conv1(x)    # [B, 64, 56, 56]
        x = self.blocks(x)      # [B, 128, 7, 7]
        x = self.conv2(x)       # [B, 512, 7, 7]
        x = self.gd_conv(x)     # [B, 512, 1, 1]
        x = x.view(x.size(0), -1)  # [B, 512]
        x = self.fc(x)          # [B, 128]
        x = self.bn_fc(x)       # [B, 128]

        # L2 normalize
        return nn.functional.normalize(x, p=2, dim=1)
