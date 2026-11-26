"""Segmentation and edge-supervision losses for EdgeStateMamba."""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F


BUILD_ID = "edge_state_mamba_losses"


def structure_loss(logit: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Weighted binary cross-entropy and weighted intersection-over-union loss."""
    logit = logit.float()
    mask = mask.float()
    weight = 1.0 + 5.0 * torch.abs(
        F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask
    )
    bce = F.binary_cross_entropy_with_logits(logit, mask, reduction="none")
    bce = (weight * bce).sum(dim=(2, 3)) / (
        weight.sum(dim=(2, 3)).clamp_min(1e-6)
    )
    probability = torch.sigmoid(logit)
    intersection = ((probability * mask) * weight).sum(dim=(2, 3))
    union = ((probability + mask) * weight).sum(dim=(2, 3))
    weighted_iou = 1.0 - (intersection + 1.0) / (
        union - intersection + 1.0
    )
    return (bce + weighted_iou).mean()


def soft_boundary(value: torch.Tensor, kernel_size: int) -> torch.Tensor:
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("boundary kernel must be an odd integer >= 3")
    padding = kernel_size // 2
    dilation = F.max_pool2d(
        value, kernel_size, stride=1, padding=padding
    )
    erosion = -F.max_pool2d(
        -value, kernel_size, stride=1, padding=padding
    )
    return (dilation - erosion).clamp(0.0, 1.0)


def soft_dice_loss(probability: torch.Tensor,
                   target: torch.Tensor) -> torch.Tensor:
    dimensions = (1, 2, 3)
    intersection = (probability * target).sum(dim=dimensions)
    denominator = probability.sum(dim=dimensions) + target.sum(
        dim=dimensions
    )
    return (
        1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    ).mean()


def supervised_edge_loss(edge_logit: torch.Tensor, mask: torch.Tensor,
                         boundary_kernel: int) -> Tuple[torch.Tensor, torch.Tensor]:
    target_full = soft_boundary(mask.float(), boundary_kernel)
    target = F.adaptive_max_pool2d(target_full, edge_logit.shape[-2:])
    positive = target.sum().detach()
    negative = (1.0 - target).sum().detach()
    positive_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 8.0)
    bce = F.binary_cross_entropy_with_logits(
        edge_logit.float(), target, pos_weight=positive_weight
    )
    dice = soft_dice_loss(torch.sigmoid(edge_logit.float()), target)
    return 0.5 * (bce + dice), target_full


def segmentation_boundary_loss(seg_logit: torch.Tensor,
                               boundary_target: torch.Tensor,
                               boundary_kernel: int) -> torch.Tensor:
    probability = torch.sigmoid(seg_logit.float())
    predicted_boundary = soft_boundary(probability, boundary_kernel)
    return soft_dice_loss(predicted_boundary, boundary_target)


def compute_total_loss(outputs: Dict[str, object], mask: torch.Tensor,
                       lambda_edge: float = 0.10,
                       lambda_seg_boundary: float = 0.05,
                       boundary_kernel: int = 5,
                       boundary_scale: float = 1.0,
                       ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if not isinstance(outputs, dict) or "seg" not in outputs:
        raise TypeError("network output must contain the primary 'seg' logit")
    if "edge" not in outputs:
        raise TypeError("network output must contain the supervised 'edge' logit")
    if lambda_edge < 0.0 or lambda_seg_boundary < 0.0:
        raise ValueError("loss weights must be non-negative")
    segmentation = structure_loss(outputs["seg"], mask)
    edge, boundary_target = supervised_edge_loss(
        outputs["edge"], mask, boundary_kernel
    )
    boundary = segmentation_boundary_loss(
        outputs["seg"], boundary_target, boundary_kernel
    )
    scale = float(max(0.0, min(1.0, boundary_scale)))
    total = (
        segmentation
        + float(lambda_edge) * edge
        + scale * float(lambda_seg_boundary) * boundary
    )
    return total, {
        "seg": segmentation,
        "edge": edge,
        "seg_boundary": boundary,
        "boundary_scale": segmentation.new_tensor(scale),
        "total": total,
    }
