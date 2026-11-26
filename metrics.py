"""Binary segmentation metrics with explicit empty-mask behavior."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import torch
import torch.nn.functional as F


METRIC_NAMES = ("dice", "iou", "mae", "boundary_f1")


def _flatten_binary(value: torch.Tensor) -> torch.Tensor:
    return (value >= 0.5).float().reshape(-1)


def dice_iou(prediction: torch.Tensor,
             target: torch.Tensor) -> Tuple[float, float]:
    predicted = _flatten_binary(prediction)
    truth = _flatten_binary(target)
    intersection = float((predicted * truth).sum().item())
    predicted_sum = float(predicted.sum().item())
    truth_sum = float(truth.sum().item())
    if predicted_sum == 0.0 and truth_sum == 0.0:
        return 1.0, 1.0
    dice = (2.0 * intersection + 1e-6) / (
        predicted_sum + truth_sum + 1e-6
    )
    union = predicted_sum + truth_sum - intersection
    iou = (intersection + 1e-6) / (union + 1e-6)
    return dice, iou


def hard_boundary(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
    if mask.ndim == 2:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        mask = mask.unsqueeze(0)
    binary = (mask >= 0.5).float()
    padding = kernel_size // 2
    dilation = F.max_pool2d(binary, kernel_size, stride=1, padding=padding)
    erosion = -F.max_pool2d(
        -binary, kernel_size, stride=1, padding=padding
    )
    return ((dilation - erosion) > 0.0).float()


def boundary_f1(prediction: torch.Tensor, target: torch.Tensor,
                boundary_kernel: int = 3,
                tolerance: int = 2) -> float:
    predicted_edge = hard_boundary(prediction, boundary_kernel)
    target_edge = hard_boundary(target, boundary_kernel)
    predicted_count = float(predicted_edge.sum().item())
    target_count = float(target_edge.sum().item())
    if predicted_count == 0.0 and target_count == 0.0:
        return 1.0
    if predicted_count == 0.0 or target_count == 0.0:
        return 0.0

    tolerance_kernel = 2 * int(tolerance) + 1
    target_band = F.max_pool2d(
        target_edge, tolerance_kernel, stride=1, padding=tolerance
    )
    predicted_band = F.max_pool2d(
        predicted_edge, tolerance_kernel, stride=1, padding=tolerance
    )
    precision = float(
        (predicted_edge * target_band).sum().item()
    ) / max(predicted_count, 1e-6)
    recall = float(
        (target_edge * predicted_band).sum().item()
    ) / max(target_count, 1e-6)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def sample_metrics(probability: torch.Tensor, target: torch.Tensor,
                   threshold: float = 0.5,
                   boundary_kernel: int = 3,
                   boundary_tolerance: int = 2) -> Dict[str, float]:
    probability = probability.float().clamp(0.0, 1.0)
    target = (target.float() >= 0.5).float()
    prediction = (probability >= threshold).float()
    dice, iou = dice_iou(prediction, target)
    mae = float(torch.abs(probability - target).mean().item())
    bf1 = boundary_f1(
        prediction, target,
        boundary_kernel=boundary_kernel,
        tolerance=boundary_tolerance,
    )
    return {
        "dice": dice,
        "iou": iou,
        "mae": mae,
        "boundary_f1": bf1,
    }


class MetricAccumulator:
    def __init__(self) -> None:
        self.totals = {name: 0.0 for name in METRIC_NAMES}
        self.count = 0

    def update(self, metrics: Dict[str, float]) -> None:
        for name in METRIC_NAMES:
            self.totals[name] += float(metrics[name])
        self.count += 1

    def compute(self) -> Dict[str, float]:
        if self.count == 0:
            raise RuntimeError("metric accumulator is empty")
        result = {
            name: self.totals[name] / self.count
            for name in METRIC_NAMES
        }
        result["count"] = self.count
        return result


def format_metrics(metrics: Dict[str, float]) -> str:
    return (
        "Dice={dice:.4f} IoU={iou:.4f} MAE={mae:.4f} "
        "BF1={boundary_f1:.4f} N={count}"
    ).format(**metrics)


def aggregate_metric_dicts(values: Iterable[Dict[str, float]]) -> Dict[str, object]:
    values = list(values)
    if not values:
        raise ValueError("cannot aggregate an empty metric list")
    result = {}
    for name in METRIC_NAMES:
        tensor = torch.tensor([item[name] for item in values], dtype=torch.float64)
        result[name] = {
            "mean": float(tensor.mean().item()),
            "std": float(tensor.std(unbiased=len(values) > 1).item()),
            "values": [float(item[name]) for item in values],
        }
    return result
