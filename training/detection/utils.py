"""
Utility functions cho RetinaFace training:
    - PriorBox: tạo anchor boxes
    - encode/decode: chuyển đổi bbox/landmark ↔ offset
    - match: gán GT cho anchors (IoU matching)
    - nms: Non-Maximum Suppression
    - MultiBoxLoss: multi-task loss (cls + bbox + landmark)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from itertools import product
from math import ceil


# ── PriorBox (anchor generation) ────────────────────────────


class PriorBox:
    """Tạo anchor boxes cho RetinaFace.

    MobileNet-0.25 config:
        stride  8 → anchors [16, 32]
        stride 16 → anchors [64, 128]
        stride 32 → anchors [256, 512]
    """

    MIN_SIZES = [[16, 32], [64, 128], [256, 512]]
    STEPS = [8, 16, 32]

    def __init__(self, image_size):
        """image_size: (H, W)"""
        self.image_size = image_size

    def forward(self):
        anchors = []
        feature_maps = [
            [ceil(self.image_size[0] / s), ceil(self.image_size[1] / s)]
            for s in self.STEPS
        ]

        for k, (fh, fw) in enumerate(feature_maps):
            for i in range(fh):
                for j in range(fw):
                    for min_size in self.MIN_SIZES[k]:
                        s_kx = min_size / self.image_size[1]
                        s_ky = min_size / self.image_size[0]
                        cx = (j + 0.5) * self.STEPS[k] / self.image_size[1]
                        cy = (i + 0.5) * self.STEPS[k] / self.image_size[0]
                        anchors.append([cx, cy, s_kx, s_ky])

        return torch.tensor(anchors, dtype=torch.float32)


# ── Box encode / decode ─────────────────────────────────────


VARIANCE = [0.1, 0.2]


def encode_bbox(matched, priors):
    """Encode GT bbox [x1,y1,x2,y2] → offset relative to prior [cx,cy,w,h]."""
    g_cxcy = (matched[:, :2] + matched[:, 2:]) / 2 - priors[:, :2]
    g_cxcy /= VARIANCE[0] * priors[:, 2:]
    g_wh = (matched[:, 2:] - matched[:, :2]) / priors[:, 2:]
    g_wh = torch.log(g_wh) / VARIANCE[1]
    return torch.cat([g_cxcy, g_wh], dim=1)


def decode_bbox(loc, priors):
    """Decode predicted offset → bbox [x1,y1,x2,y2]."""
    boxes = torch.cat([
        priors[:, :2] + loc[:, :2] * VARIANCE[0] * priors[:, 2:],
        priors[:, 2:] * torch.exp(loc[:, 2:] * VARIANCE[1]),
    ], dim=1)
    boxes[:, :2] -= boxes[:, 2:] / 2
    boxes[:, 2:] += boxes[:, :2]
    return boxes


def encode_landmarks(matched, priors):
    """Encode GT landmarks → offset relative to prior."""
    ldm = matched.reshape(-1, 5, 2) - priors[:, :2].unsqueeze(1)
    ldm /= VARIANCE[0] * priors[:, 2:].unsqueeze(1)
    return ldm.reshape(-1, 10)


def decode_landmarks(pred, priors):
    """Decode predicted offset → landmark coords."""
    ldm = pred.reshape(-1, 5, 2) * VARIANCE[0] * priors[:, 2:].unsqueeze(1)
    ldm += priors[:, :2].unsqueeze(1)
    return ldm.reshape(-1, 10)


# ── NMS ──────────────────────────────────────────────────────


def nms(boxes, scores, threshold=0.4):
    """Non-Maximum Suppression.

    Args:
        boxes: [N, 4] — x1, y1, x2, y2
        scores: [N]
        threshold: IoU threshold
    Returns:
        keep: indices to keep
    """
    if boxes.numel() == 0:
        return torch.tensor([], dtype=torch.long)

    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    _, order = scores.sort(descending=True)
    keep = []

    while order.numel() > 0:
        i = order[0].item()
        keep.append(i)
        if order.numel() == 1:
            break

        xx1 = torch.clamp(x1[order[1:]], min=x1[i].item())
        yy1 = torch.clamp(y1[order[1:]], min=y1[i].item())
        xx2 = torch.clamp(x2[order[1:]], max=x2[i].item())
        yy2 = torch.clamp(y2[order[1:]], max=y2[i].item())

        inter = torch.clamp(xx2 - xx1, min=0) * torch.clamp(yy2 - yy1, min=0)
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        ids = (iou <= threshold).nonzero(as_tuple=False).squeeze(1)
        if ids.numel() == 0:
            break
        order = order[ids + 1]

    return torch.tensor(keep, dtype=torch.long)


# ── Matching ─────────────────────────────────────────────────


def _point_form(boxes):
    """Convert [cx, cy, w, h] → [x1, y1, x2, y2]."""
    return torch.cat([
        boxes[:, :2] - boxes[:, 2:] / 2,
        boxes[:, :2] + boxes[:, 2:] / 2,
    ], dim=1)


def _intersect(box_a, box_b):
    A, B = box_a.size(0), box_b.size(0)
    max_xy = torch.min(
        box_a[:, 2:].unsqueeze(1).expand(A, B, 2),
        box_b[:, 2:].unsqueeze(0).expand(A, B, 2),
    )
    min_xy = torch.max(
        box_a[:, :2].unsqueeze(1).expand(A, B, 2),
        box_b[:, :2].unsqueeze(0).expand(A, B, 2),
    )
    inter = torch.clamp(max_xy - min_xy, min=0)
    return inter[:, :, 0] * inter[:, :, 1]


def _jaccard(box_a, box_b):
    inter = _intersect(box_a, box_b)
    area_a = ((box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1]))
    area_a = area_a.unsqueeze(1).expand_as(inter)
    area_b = ((box_b[:, 2] - box_b[:, 0]) * (box_b[:, 3] - box_b[:, 1]))
    area_b = area_b.unsqueeze(0).expand_as(inter)
    return inter / (area_a + area_b - inter)


def match_priors(threshold, truths, priors, labels, landmarks,
                 loc_t, conf_t, landm_t, landm_valid_t, idx):
    """Gán ground-truth cho prior boxes dựa trên IoU.

    Chiến lược:
        1. Mỗi GT → best matching prior (bắt buộc match)
        2. Mỗi prior → best matching GT nếu IoU > threshold

    landm_valid_t: đánh dấu anchor nào có landmark GT THẬT (khác -1) —
    WIDER FACE chỉ một phần ảnh được gán nhãn 5 điểm mốc, phần còn lại
    landmark = -1 (không annotate). Không lọc phần này sẽ khiến landmark
    loss học trên toạ độ rác, làm loss bung số và nhiễu gradient.
    """
    overlaps = _jaccard(truths, _point_form(priors))

    # Best prior cho mỗi GT
    best_prior_overlap, best_prior_idx = overlaps.max(1)

    # Best GT cho mỗi prior
    best_truth_overlap, best_truth_idx = overlaps.max(0)

    # Đảm bảo mỗi GT có ít nhất 1 prior match
    best_truth_overlap.index_fill_(0, best_prior_idx, 2.0)
    for j in range(best_prior_idx.size(0)):
        best_truth_idx[best_prior_idx[j]] = j

    matches = truths[best_truth_idx]          # [num_priors, 4]
    conf = labels[best_truth_idx]             # [num_priors]
    conf[best_truth_overlap < threshold] = 0  # background

    loc_t[idx] = encode_bbox(matches, priors)

    matches_ldm = landmarks[best_truth_idx]   # [num_priors, 10]
    landm_t[idx] = encode_landmarks(matches_ldm, priors)

    # Landmark hợp lệ khi TẤT CẢ 10 giá trị != -1 (dataset gán -1 đồng loạt
    # cho mặt không có landmark, nên chỉ cần kiểm tra 1 cột đại diện)
    landm_valid_t[idx] = matches_ldm[:, 0] > 0

    conf_t[idx] = conf


# ── MultiBoxLoss ─────────────────────────────────────────────


class MultiBoxLoss(nn.Module):
    """Multi-task loss cho RetinaFace.

    L = L_cls + lambda_bbox * L_bbox + lambda_ldm * L_ldm

    Classification: Cross Entropy + Hard Negative Mining (neg:pos = 7:1)
    BBox/Landmark: Smooth L1 (chỉ positive samples)
    """

    def __init__(self, overlap_thresh=0.35, neg_pos_ratio=7,
                 bbox_weight=2.0, landmark_weight=1.0):
        super().__init__()
        self.threshold = overlap_thresh
        self.negpos_ratio = neg_pos_ratio
        self.bbox_weight = bbox_weight
        self.landmark_weight = landmark_weight

    def forward(self, predictions, priors, targets):
        """
        Args:
            predictions: (cls [B,N,2], bbox [B,N,4], ldm [B,N,10])
            priors: [N, 4] — cx, cy, w, h (normalized)
            targets: list of [Ni, 15] tensors per image
        """
        cls_pred, bbox_pred, ldm_pred = predictions
        batch_size = cls_pred.size(0)
        num_priors = priors.size(0)

        loc_t = torch.zeros(batch_size, num_priors, 4)
        conf_t = torch.zeros(batch_size, num_priors, dtype=torch.long)
        landm_t = torch.zeros(batch_size, num_priors, 10)
        landm_valid_t = torch.zeros(batch_size, num_priors, dtype=torch.bool)

        for idx in range(batch_size):
            gt = targets[idx]
            if gt.numel() == 0:
                continue
            truths = gt[:, :4]
            landmarks = gt[:, 4:14]
            labels = gt[:, 14].long()

            match_priors(self.threshold, truths, priors, labels, landmarks,
                         loc_t, conf_t, landm_t, landm_valid_t, idx)

        device = cls_pred.device
        loc_t = loc_t.to(device)
        conf_t = conf_t.to(device)
        landm_t = landm_t.to(device)
        landm_valid_t = landm_valid_t.to(device)

        pos = conf_t > 0  # [B, N]
        num_pos = pos.long().sum()

        if num_pos == 0:
            return (
                torch.tensor(0.0, device=device, requires_grad=True),
                torch.tensor(0.0, device=device, requires_grad=True),
                torch.tensor(0.0, device=device, requires_grad=True),
            )

        # ── BBox loss ──
        pos_mask = pos.unsqueeze(2).expand_as(bbox_pred)
        loss_bbox = F.smooth_l1_loss(
            bbox_pred[pos_mask].view(-1, 4),
            loc_t[pos_mask].view(-1, 4),
            reduction="sum",
        )

        # ── Landmark loss ──
        # Chỉ tính trên anchor dương CÓ landmark GT hợp lệ (khác -1) — xem
        # giải thích trong match_priors(). Nếu batch này không có anchor nào
        # đủ điều kiện (hiếm khi batch nhỏ), loss = 0 để tránh chia 0.
        pos_ldm = pos & landm_valid_t
        num_pos_ldm = pos_ldm.long().sum()

        if num_pos_ldm > 0:
            pos_mask_ldm = pos_ldm.unsqueeze(2).expand_as(ldm_pred)
            loss_ldm = F.smooth_l1_loss(
                ldm_pred[pos_mask_ldm].view(-1, 10),
                landm_t[pos_mask_ldm].view(-1, 10),
                reduction="sum",
            )
        else:
            loss_ldm = torch.tensor(0.0, device=device, requires_grad=True)

        # ── Classification loss + hard negative mining ──
        batch_conf = cls_pred.view(-1, 2)
        loss_c_all = F.cross_entropy(
            batch_conf, conf_t.view(-1), reduction="none"
        ).view(batch_size, -1)

        # Zero out positives for mining negatives
        loss_c_all[pos] = 0

        # Sort negatives by loss
        _, loss_idx = loss_c_all.sort(1, descending=True)
        _, idx_rank = loss_idx.sort(1)

        num_pos_per = pos.long().sum(1, keepdim=True)
        num_neg = torch.clamp(self.negpos_ratio * num_pos_per, max=num_priors - 1)
        neg = idx_rank < num_neg.expand_as(idx_rank)

        pos_neg = pos | neg
        cls_selected = cls_pred[pos_neg.unsqueeze(2).expand_as(cls_pred)].view(-1, 2)
        conf_selected = conf_t[pos_neg]
        loss_cls = F.cross_entropy(cls_selected, conf_selected, reduction="sum")

        # Normalize
        N = num_pos.float()
        loss_cls /= N
        loss_bbox /= N
        if num_pos_ldm > 0:
            loss_ldm /= num_pos_ldm.float()

        return loss_cls, self.bbox_weight * loss_bbox, self.landmark_weight * loss_ldm
