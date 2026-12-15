"""
ArcFace (Additive Angular Margin Loss) head cho face recognition.

Thay thế softmax loss thông thường bằng angular margin loss,
giúp embedding có discriminative power cao hơn.

L = -log(exp(s * cos(theta_yi + m)) / (exp(s * cos(theta_yi + m)) + sum(exp(s * cos(theta_j)))))

Trong đó:
    s = scale factor (64)
    m = angular margin (0.5 radians ≈ 28.6°)
    theta_yi = góc giữa feature vector và weight của class đúng

References:
    Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face
    Recognition", CVPR 2019.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceHead(nn.Module):
    """ArcFace classification head.

    Args:
        embedding_dim: chiều embedding từ backbone (128)
        num_classes: số identities trong training set
        s: scale factor (default: 64.0)
        m: angular margin in radians (default: 0.5)
        easy_margin: dùng easy margin thay vì hard margin
    """

    def __init__(self, embedding_dim=128, num_classes=10575, s=64.0, m=0.5,
                 easy_margin=False):
        super().__init__()
        self.s = s
        self.m = m
        self.easy_margin = easy_margin

        # Weight matrix: mỗi cột là center vector của 1 identity
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

        self.set_margin(m)

    def set_margin(self, m):
        """Đặt lại margin và tính trước các hằng số liên quan.

        Dùng cho margin warmup: train from scratch với m = 0.5 ngay từ đầu
        khiến logit lớp đúng luôn âm (vì cos(theta) ~ 0 lúc khởi tạo, cộng
        margin thành > 90 độ), model kẹt ở điểm cân bằng và accuracy đứng ở 0.
        Giải pháp: bắt đầu m = 0, tăng dần lên giá trị đích.

        Khi m = 0: cos_m = 1, sin_m = 0, th = -1 → phi = cosine,
        tức là softmax trên cosine thuần, không có margin.
        """
        self.m = m
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        # Threshold để đảm bảo cos(theta + m) monotonically decreasing
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def cosine(self, embeddings):
        """cos(theta) giữa embedding và tâm mỗi lớp, không margin (để đo acc)."""
        return F.linear(embeddings, F.normalize(self.weight.float(), p=2, dim=1))

    def forward(self, embeddings, labels):
        """
        Args:
            embeddings: [B, embedding_dim] — L2-normalized
            labels: [B] — class indices
        Returns:
            logits: [B, num_classes] — scaled cosine similarities with margin
        """
        # Normalize weight
        w = F.normalize(self.weight, p=2, dim=1)

        # Cosine similarity: cos(theta)
        cosine = F.linear(embeddings, w)  # [B, num_classes]
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        # sin(theta) = sqrt(1 - cos^2(theta))
        sine = torch.sqrt(1.0 - cosine.pow(2))

        # cos(theta + m) = cos(theta)*cos(m) - sin(theta)*sin(m)
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        # One-hot encode labels
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        # Áp dụng margin chỉ cho class đúng
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        logits *= self.s

        return logits
