"""Train EdgeStateMamba from random initialization.

All six datasets use the same network and training pipeline, with options
for input channels, augmentation, losses and optimization. Validation selects
the checkpoint; test data is discovered after all training runs finish.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
import random
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR

from data import (
    BUILD_ID as DATA_BUILD_ID,
    PathPair,
    build_loader,
    decode_mask_spec,
    discover_split,
    read_mask_union,
)
from losses import BUILD_ID as LOSS_BUILD_ID, compute_total_loss
from metrics import (
    METRIC_NAMES,
    MetricAccumulator,
    aggregate_metric_dicts,
    format_metrics,
    sample_metrics,
)
from edge_state_mamba import BUILD_ID as NETWORK_BUILD_ID, MK_UNet


TRAIN_BUILD_ID = "edge_state_mamba_train"
DEFAULT_SEEDS = [42, 123, 3407, 666, 2026]


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).lower()
    if value in {"true", "1", "yes", "y", "on"}:
        return True
    if value in {"false", "0", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("expected a boolean value")


def parse_float_list(value) -> List[float]:
    if isinstance(value, list):
        return [float(item) for item in value]
    result = [
        float(item.strip()) for item in str(value).split(",") if item.strip()
    ]
    if not result:
        raise argparse.ArgumentTypeError("expected at least one float")
    return result


def parse_int_list(value) -> List[int]:
    if isinstance(value, list):
        return [int(item) for item in value]
    result = [
        int(item.strip()) for item in str(value).split(",") if item.strip()
    ]
    if not result:
        raise argparse.ArgumentTypeError("expected at least one integer")
    return result


def set_seed(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not bool(deterministic)


def _count_mask_types(pairs: Sequence[PathPair]) -> Dict[str, int]:
    return {
        "single_mask_samples": sum(len(paths) == 1 for _, paths in pairs),
        "multi_mask_samples": sum(len(paths) > 1 for _, paths in pairs),
        "empty_mask_samples": sum(len(paths) == 0 for _, paths in pairs),
    }


def prepare_train_val(opt):
    """Discover paired paths only; do not hash images or inspect test."""
    dataset_root = Path(opt.dataset_root).expanduser().resolve()
    allow_empty = bool(
        opt.allow_normal_without_mask and opt.dataset.casefold() == "busi"
    )
    train_pairs = discover_split(
        str(dataset_root), "train", opt.image_dir_name, opt.mask_dir_name,
        allow_normal_without_mask=allow_empty,
    )
    val_pairs = discover_split(
        str(dataset_root), "val", opt.image_dir_name, opt.mask_dir_name,
        allow_normal_without_mask=allow_empty,
    )
    manifest = {
        "dataset": opt.dataset,
        "dataset_root": str(dataset_root),
        "color_mode": opt.color_mode,
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "test_count": None,
        "test_split_inspected": False,
        "cross_split_content_audit": "skipped",
        "train_mask_types": _count_mask_types(train_pairs),
        "val_mask_types": _count_mask_types(val_pairs),
    }
    return train_pairs, val_pairs, manifest


def discover_test(opt):
    dataset_root = Path(opt.dataset_root).expanduser().resolve()
    allow_empty = bool(
        opt.allow_normal_without_mask and opt.dataset.casefold() == "busi"
    )
    return discover_split(
        str(dataset_root), "test", opt.image_dir_name, opt.mask_dir_name,
        allow_normal_without_mask=allow_empty,
    )


def original_hw(original_shapes, index: int) -> Tuple[int, int]:
    if torch.is_tensor(original_shapes):
        if original_shapes.ndim != 2 or original_shapes.shape[1] != 2:
            raise ValueError("invalid original shape tensor")
        return (
            int(original_shapes[index, 0].item()),
            int(original_shapes[index, 1].item()),
        )
    if (isinstance(original_shapes, (list, tuple))
            and len(original_shapes) == 2
            and torch.is_tensor(original_shapes[0])):
        return (
            int(original_shapes[0][index].item()),
            int(original_shapes[1][index].item()),
        )
    item = original_shapes[index]
    return int(item[0]), int(item[1])


def _autocast(enabled: bool):
    if enabled:
        return torch.cuda.amp.autocast(enabled=True)
    return nullcontext()


def _model_target(model: torch.nn.Module) -> MK_UNet:
    return model.module if hasattr(model, "module") else model


def _gradient_failures(model: torch.nn.Module) -> List[str]:
    failures = []
    for name, parameter in model.named_parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            failures.append(name)
    return failures


def _delayed_warmup(epoch: int, start_epoch: int,
                    warmup_epochs: int) -> float:
    if epoch <= start_epoch:
        return 0.0
    if warmup_epochs <= 1:
        return 1.0
    return min(
        1.0, max(0.0, (epoch - start_epoch) / float(warmup_epochs))
    )


class ModelEMA:
    """Exponential moving average of parameters from the current training run."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        if not 0.0 < decay < 1.0:
            raise ValueError("EMA decay must lie in (0, 1)")
        self.ema = copy.deepcopy(_model_target(model)).eval()
        for parameter in self.ema.parameters():
            parameter.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        decay = min(
            self.decay,
            (1.0 + self.updates) / (10.0 + self.updates),
        )
        source = _model_target(model).state_dict()
        for name, value in self.ema.state_dict().items():
            current = source[name].detach()
            if value.is_floating_point():
                value.mul_(decay).add_(current, alpha=1.0 - decay)
            else:
                value.copy_(current)


def train_one_epoch(loader, model, optimizer, scheduler, scaler, ema,
                    epoch: int, opt,
                    device: torch.device) -> Tuple[float, dict]:
    model.train()
    rates = opt.size_rates if opt.multiscale else [1.0]
    edge_scale = _delayed_warmup(
        epoch, opt.edge_start_epoch, opt.edge_warmup_epochs
    )
    boundary_scale = _delayed_warmup(
        epoch, opt.boundary_start_epoch, opt.boundary_warmup_epochs
    )
    _model_target(model).set_edge_scale(edge_scale)

    total_loss = 0.0
    successful_steps = 0
    skipped_steps = 0
    amp_recoveries = 0
    attempted_steps = 0
    last_parts = None
    last_rate = 1.0
    start = time.time()

    for loader_step, (images, masks) in enumerate(loader, start=1):
        base_images = images.to(device, non_blocking=True)
        base_masks = masks.float().to(device, non_blocking=True)
        if opt.multiscale and opt.multiscale_mode == "cycle":
            active_rates = [rates[(epoch + loader_step - 2) % len(rates)]]
        else:
            active_rates = rates

        for rate in active_rates:
            last_rate = float(rate)
            attempted_steps += 1
            if abs(rate - 1.0) < 1e-8:
                scaled_images = base_images
                scaled_masks = base_masks
            else:
                size = int(round(opt.img_size * rate / 32.0) * 32)
                scaled_images = F.interpolate(
                    base_images, size=(size, size), mode="bilinear",
                    align_corners=False
                )
                scaled_masks = F.interpolate(
                    base_masks, size=(size, size), mode="nearest"
                )

            def forward_loss(use_amp: bool):
                with _autocast(use_amp):
                    current_outputs = model(scaled_images)
                return compute_total_loss(
                    current_outputs,
                    scaled_masks,
                    lambda_edge=opt.lambda_edge,
                    lambda_seg_boundary=opt.lambda_seg_boundary,
                    boundary_kernel=opt.loss_boundary_kernel,
                    boundary_scale=boundary_scale,
                )

            amp_active = bool(opt.amp and device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss, parts = forward_loss(amp_active)
            # Calling scale here also initializes GradScaler's lazy state if
            # the very first loss is non-finite, allowing a safe manual scale
            # backoff before the FP32 retry.
            scaled_loss = scaler.scale(loss)
            finite_update = bool(torch.isfinite(loss).item())
            failures = []
            if finite_update:
                scaled_loss.backward()
                scaler.unscale_(optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), opt.clip, error_if_nonfinite=False
                )
                finite_update = bool(torch.isfinite(total_norm).item())
                if not finite_update:
                    failures = _gradient_failures(model)

            if finite_update:
                scaler.step(optimizer)
                scaler.update()
            elif amp_active:
                # Retry a non-finite mixed-precision update in full precision.
                optimizer.zero_grad(set_to_none=True)
                if torch.isfinite(loss):
                    scaler.update()
                else:
                    next_scale = max(float(scaler.get_scale()) * 0.5, 1.0)
                    scaler.update(new_scale=next_scale)
                loss, parts = forward_loss(False)
                if torch.isfinite(loss):
                    loss.backward()
                    total_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), opt.clip,
                        error_if_nonfinite=False,
                    )
                else:
                    total_norm = loss.new_tensor(float("nan"))
                if torch.isfinite(loss) and torch.isfinite(total_norm):
                    optimizer.step()
                    amp_recoveries += 1
                    logging.warning(
                        "Recovered update in FP32 epoch=%d step=%d "
                        "rate=%.3f prior_failures=%s",
                        epoch, loader_step, rate, failures[:8],
                    )
                else:
                    failures = _gradient_failures(model)
                    skipped_steps += 1
                    optimizer.zero_grad(set_to_none=True)
                    logging.error(
                        "FP32 recovery failed epoch=%d step=%d rate=%.3f "
                        "parameters=%s",
                        epoch, loader_step, rate, failures[:8],
                    )
                    if skipped_steps > opt.max_nonfinite_skips_per_epoch:
                        raise FloatingPointError(
                            "more than %d FP32 recovery failures in epoch %d; "
                            "examples=%s"
                            % (
                                opt.max_nonfinite_skips_per_epoch,
                                epoch,
                                failures[:8],
                            )
                        )
                    continue
            else:
                raise FloatingPointError(
                    "non-finite full-precision update epoch=%d step=%d "
                    "rate=%.3f parameters=%s"
                    % (epoch, loader_step, rate, failures[:8])
                )

            scheduler.step()
            ema.update(model)
            successful_steps += 1
            last_parts = parts
            total_loss += float(loss.detach().item())

        if loader_step % opt.log_interval == 0 or loader_step == len(loader):
            if last_parts is None:
                raise RuntimeError("no successful optimizer update completed")
            print(
                "%s Epoch [%03d/%03d] Step [%04d/%04d] Rate %.2f "
                "LR %.6f Loss %.4f Seg %.4f Edge %.4f Bnd %.4f "
                "EdgeScale %.2f OptSteps %d Recovered %d Skipped %d "
                "AMPScale %.1f"
                % (
                    datetime.now(), epoch, opt.epochs,
                    loader_step, len(loader), last_rate,
                    optimizer.param_groups[0]["lr"],
                    float(last_parts["total"].detach().item()),
                    float(last_parts["seg"].detach().item()),
                    float(last_parts["edge"].detach().item()),
                    float(last_parts["seg_boundary"].detach().item()),
                    edge_scale, successful_steps, amp_recoveries,
                    skipped_steps,
                    float(scaler.get_scale()),
                )
            )

    if successful_steps == 0:
        raise RuntimeError("epoch completed without an optimizer update")
    diagnostics = {
        "attempted_steps": attempted_steps,
        "optimizer_steps": successful_steps,
        "skipped_steps": skipped_steps,
        "amp_fp32_recoveries": amp_recoveries,
        "amp_scale": float(scaler.get_scale()),
        "edge_scale": edge_scale,
        "boundary_scale": boundary_scale,
        "edge_state": _model_target(model).edge_diagnostics(),
        "time_seconds": time.time() - start,
    }
    return total_loss / successful_steps, diagnostics


@torch.no_grad()
def evaluate(loader, model, opt, device: torch.device) -> Dict[str, float]:
    model.eval()
    _model_target(model).set_edge_scale(1.0)
    accumulator = MetricAccumulator()
    for pack in loader:
        images, _, shapes, _, mask_specs, _ = pack
        images = images.to(device, non_blocking=True)
        with _autocast(opt.amp and device.type == "cuda"):
            outputs = model(images)
            logits = outputs["seg"]
        for index in range(images.shape[0]):
            height, width = original_hw(shapes, index)
            probability = F.interpolate(
                logits[index:index + 1].float(),
                size=(height, width), mode="bilinear", align_corners=False
            ).sigmoid().squeeze().cpu()
            target_array = read_mask_union(
                decode_mask_spec(mask_specs[index]),
                image_shape=(height, width),
                threshold=opt.mask_threshold,
            )
            target = torch.from_numpy(target_array)
            accumulator.update(sample_metrics(
                probability,
                target,
                threshold=opt.pred_threshold,
                boundary_kernel=opt.metric_boundary_kernel,
                boundary_tolerance=opt.boundary_tolerance,
            ))
    return accumulator.compute()


def selection_score(metrics: Dict[str, float]):
    return (
        round(metrics["dice"], 8),
        round(metrics["boundary_f1"], 8),
        -round(metrics["mae"], 8),
    )


def save_checkpoint(path: Path, selected_model, raw_model, optimizer,
                    scheduler, scaler, ema: ModelEMA,
                    epoch: int, seed: int, val_metrics: dict,
                    opt) -> None:
    torch.save({
        # Test/evaluation always loads this validation-selected EMA state.
        "model": _model_target(selected_model).state_dict(),
        # Retain raw parameters alongside the selected EMA parameters.
        "raw_model": _model_target(raw_model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "ema_updates": ema.updates,
        "selection_model": "in_run_ema",
        "epoch": epoch,
        "seed": seed,
        "val_metrics": val_metrics,
        "config": vars(opt),
        "initialization": "random_from_scratch",
        "pretrained": False,
        "network_build": NETWORK_BUILD_ID,
        "train_build": TRAIN_BUILD_ID,
    }, str(path))


def load_checkpoint(path: Path, device: torch.device):
    try:
        return torch.load(str(path), map_location=device, weights_only=True)
    except TypeError:
        return torch.load(str(path), map_location=device)


def write_json(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, ensure_ascii=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--ablation", choices=["full", "no_edge_conditioning", "no_edge_loss"], default="full")
    parser.add_argument(
        "--dataset", type=str, required=False,
        choices=["BUSI", "ISIC18", "ColonDB", "ClinicDB", "DSB18", "EM"]
    )
    parser.add_argument("--dataset_root", type=str, required=False)
    parser.add_argument("--image_dir_name", type=str, default="images")
    parser.add_argument("--mask_dir_name", type=str, default="masks")
    parser.add_argument(
        "--color_mode", type=str, default="rgb", choices=["rgb", "gray"]
    )
    parser.add_argument(
        "--allow_normal_without_mask", type=str2bool, default=True
    )
    parser.add_argument(
        "--normalization", type=str, default="imagenet",
        choices=["imagenet", "zero_one"]
    )
    parser.add_argument("--mask_threshold", type=float, default=127.0)

    parser.add_argument(
        "--channels", type=parse_int_list,
        default=[16, 32, 64, 96, 160]
    )
    parser.add_argument("--edge_hidden_channels", type=int, default=8)
    parser.add_argument("--maximum_edge_mix", type=float, default=0.50)

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--eta_min", type=float, default=1e-6)
    parser.add_argument("--batchsize", type=int, default=8)
    parser.add_argument("--test_batchsize", type=int, default=8)
    parser.add_argument("--img_size", type=int, default=352)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--augmentation", type=str2bool, default=True)
    parser.add_argument(
        "--photometric_augmentation", type=str2bool, default=False
    )
    parser.add_argument("--multiscale", type=str2bool, default=True)
    parser.add_argument(
        "--size_rates", type=parse_float_list,
        default=[0.75, 1.0, 1.25]
    )
    parser.add_argument(
        "--multiscale_mode", type=str, default="all",
        choices=["all", "cycle"]
    )
    parser.add_argument("--train_drop_last", type=str2bool, default=True)

    parser.add_argument("--edge_start_epoch", type=int, default=20)
    parser.add_argument("--edge_warmup_epochs", type=int, default=30)
    parser.add_argument("--boundary_start_epoch", type=int, default=10)
    parser.add_argument("--boundary_warmup_epochs", type=int, default=20)
    parser.add_argument("--lambda_edge", type=float, default=0.10)
    parser.add_argument("--lambda_seg_boundary", type=float, default=0.05)
    parser.add_argument("--loss_boundary_kernel", type=int, default=5)

    parser.add_argument(
        "--scheduler", type=str, default="warmup_poly",
        choices=["warmup_poly", "cosine"]
    )
    parser.add_argument("--lr_warmup_epochs", type=int, default=3)
    parser.add_argument("--poly_power", type=float, default=0.9)
    parser.add_argument("--ema_decay", type=float, default=0.999)

    parser.add_argument("--amp", type=str2bool, default=True)
    parser.add_argument("--amp_init_scale", type=float, default=128.0)
    parser.add_argument("--amp_growth_interval", type=int, default=50000)
    parser.add_argument(
        "--max_nonfinite_skips_per_epoch", type=int, default=2
    )
    parser.add_argument("--max_nonfinite_skips_total", type=int, default=5)
    parser.add_argument("--deterministic", type=str2bool, default=True)
    parser.add_argument("--require_cuda", type=str2bool, default=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--seeds", type=parse_int_list, default=DEFAULT_SEEDS
    )

    parser.add_argument("--pred_threshold", type=float, default=0.5)
    parser.add_argument("--metric_boundary_kernel", type=int, default=3)
    parser.add_argument("--boundary_tolerance", type=int, default=2)
    parser.add_argument("--reference_dice", type=float, default=None)
    parser.add_argument("--smoke", type=str2bool, default=False)
    parser.add_argument("--evaluate_checkpoint", type=str, default="")
    parser.add_argument("--data_check_only", type=str2bool, default=False)
    parser.add_argument(
        "--save_root", type=str,
        default="./model_pth/edge_state_mamba_from_scratch"
    )
    parser.add_argument(
        "--log_root", type=str,
        default="./logs/edge_state_mamba_from_scratch"
    )
    parser.add_argument("--log_interval", type=int, default=100)
    return parser


def parse_options():
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=str, default=None)
    known, _ = bootstrap.parse_known_args()
    parser = build_parser()
    if known.config:
        with open(known.config, "r", encoding="utf-8") as file:
            defaults = json.load(file)
        valid = {action.dest for action in parser._actions}
        unknown = sorted(set(defaults) - valid)
        if unknown:
            raise ValueError("unknown config keys: " + ", ".join(unknown))
        parser.set_defaults(**defaults)
    return parser.parse_args()


def validate_options(opt) -> None:
    if opt.ablation == "no_edge_loss":
        opt.lambda_edge = 0.0
    if not opt.dataset or not opt.dataset_root:
        raise ValueError("dataset and dataset_root are required")
    expected_mode = {
        "BUSI": "gray",
        "ISIC18": "rgb",
        "ColonDB": "rgb",
        "ClinicDB": "rgb",
        "DSB18": "rgb",
        "EM": "gray",
    }[opt.dataset]
    if opt.color_mode != expected_mode:
        raise ValueError(
            "%s requires color_mode=%s" % (opt.dataset, expected_mode)
        )
    if len(opt.channels) != 5 or any(value < 1 for value in opt.channels):
        raise ValueError("channels must contain five positive integers")
    if opt.runs < 1 or opt.runs > len(opt.seeds):
        raise ValueError("runs must not exceed the supplied seed count")
    if (not opt.smoke and not opt.evaluate_checkpoint
            and not opt.data_check_only and opt.runs != 5):
        raise ValueError(
            "formal training requires exactly 5 runs; use --smoke true "
            "for a non-reportable one-run check"
        )
    if opt.epochs < 1 or opt.batchsize < 1 or opt.img_size < 32:
        raise ValueError("invalid epochs, batch size, or image size")
    if opt.img_size % 32 != 0:
        raise ValueError("img_size must be divisible by 32")
    if any(rate <= 0.0 for rate in opt.size_rates):
        raise ValueError("all multiscale rates must be positive")
    if opt.edge_hidden_channels < 1:
        raise ValueError("edge_hidden_channels must be positive")
    if not 0.0 < opt.maximum_edge_mix < 1.0:
        raise ValueError("maximum_edge_mix must lie in (0, 1)")
    if min(
        opt.edge_start_epoch, opt.edge_warmup_epochs,
        opt.boundary_start_epoch, opt.boundary_warmup_epochs,
        opt.lr_warmup_epochs,
    ) < 0:
        raise ValueError("warmup epochs must be non-negative")
    if opt.lambda_edge < 0.0 or opt.lambda_seg_boundary < 0.0:
        raise ValueError("loss weights must be non-negative")
    if opt.loss_boundary_kernel < 3 or opt.loss_boundary_kernel % 2 == 0:
        raise ValueError("loss_boundary_kernel must be odd and >= 3")
    if opt.poly_power <= 0.0:
        raise ValueError("poly_power must be positive")
    if not 0.0 < opt.ema_decay < 1.0:
        raise ValueError("ema_decay must lie in (0, 1)")
    if opt.amp_init_scale < 1.0:
        raise ValueError("amp_init_scale must be >= 1")
    if opt.max_nonfinite_skips_per_epoch < 0:
        raise ValueError("max_nonfinite_skips_per_epoch must be non-negative")
    if opt.max_nonfinite_skips_total < 0:
        raise ValueError("max_nonfinite_skips_total must be non-negative")


def configure_logging(log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        handlers=[
            logging.FileHandler(str(log_path), encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def build_model(opt) -> MK_UNet:
    model = MK_UNet(
        num_classes=1,
        in_channels=1 if opt.color_mode == "gray" else 3,
        channels=opt.channels,
        edge_hidden_channels=opt.edge_hidden_channels,
        maximum_edge_mix=opt.maximum_edge_mix,
    )
    model.mamba4.disable_edge_conditioning = (getattr(opt, "ablation", "full") == "no_edge_conditioning")
    return model


def build_optimizer(model: torch.nn.Module, opt):
    decay_parameters = []
    no_decay_parameters = []
    no_decay_tokens = (
        "bias", "norm", "bn", "alpha_", "gamma", "edge_mix"
    )
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim <= 1 or any(
                token in name.casefold() for token in no_decay_tokens):
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)
    optimizer = torch.optim.AdamW([
        {
            "params": decay_parameters,
            "lr": opt.lr,
            "weight_decay": opt.weight_decay,
            "group_name": "decay",
        },
        {
            "params": no_decay_parameters,
            "lr": opt.lr,
            "weight_decay": 0.0,
            "group_name": "no_decay",
        },
    ])
    metadata = {
        "decay_parameters": sum(p.numel() for p in decay_parameters),
        "no_decay_parameters": sum(p.numel() for p in no_decay_parameters),
        "weight_decay": opt.weight_decay,
    }
    return optimizer, metadata


def build_scheduler(optimizer, opt, updates_per_epoch: int):
    total_steps = max(1, int(opt.epochs * updates_per_epoch))
    if opt.scheduler == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=opt.eta_min
        )
        return scheduler, {
            "name": "cosine",
            "total_optimizer_steps": total_steps,
            "eta_min": opt.eta_min,
        }

    warmup_steps = min(
        total_steps - 1,
        max(0, int(opt.lr_warmup_epochs * updates_per_epoch)),
    )
    minimum_factor = min(1.0, max(0.0, opt.eta_min / opt.lr))

    def lr_factor(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.1 + 0.9 * step / float(warmup_steps)
        denominator = max(1, total_steps - warmup_steps)
        progress = min(
            1.0, max(0.0, (step - warmup_steps) / float(denominator))
        )
        polynomial = (1.0 - progress) ** float(opt.poly_power)
        return minimum_factor + (1.0 - minimum_factor) * polynomial

    scheduler = LambdaLR(optimizer, lr_lambda=lr_factor)
    return scheduler, {
        "name": "warmup_poly",
        "total_optimizer_steps": total_steps,
        "warmup_optimizer_steps": warmup_steps,
        "poly_power": opt.poly_power,
        "eta_min": opt.eta_min,
    }


def evaluate_checkpoint_only(opt, val_pairs, data_manifest,
                             device: torch.device,
                             timestamp: str) -> None:
    checkpoint_path = Path(opt.evaluate_checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "checkpoint does not exist: %s" % checkpoint_path
        )
    checkpoint = load_checkpoint(checkpoint_path, device)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise RuntimeError("checkpoint does not contain a model state dictionary")
    model = build_model(opt).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)

    val_loader = build_loader(
        val_pairs, opt.test_batchsize, opt.img_size, "val", opt.color_mode,
        augmentation=False, photometric_augmentation=False,
        normalization=opt.normalization, mask_threshold=opt.mask_threshold,
        shuffle=False, num_workers=opt.num_workers,
        pin_memory=device.type == "cuda", seed=opt.seeds[0], drop_last=False,
    )
    val_metrics = evaluate(val_loader, model, opt, device)

    test_pairs = discover_test(opt)
    test_loader = build_loader(
        test_pairs, opt.test_batchsize, opt.img_size, "test", opt.color_mode,
        augmentation=False, photometric_augmentation=False,
        normalization=opt.normalization, mask_threshold=opt.mask_threshold,
        shuffle=False, num_workers=opt.num_workers,
        pin_memory=device.type == "cuda", seed=opt.seeds[0], drop_last=False,
    )
    test_metrics = evaluate(test_loader, model, opt, device)
    print("Checkpoint Val: " + format_metrics(val_metrics))
    print("Checkpoint Test: " + format_metrics(test_metrics))

    data_manifest["test_count"] = len(test_pairs)
    data_manifest["test_split_inspected"] = True
    result = {
        "experiment": "EdgeStateMamba checkpoint evaluation",
        "timestamp": timestamp,
        "checkpoint": str(checkpoint_path),
        "network_build": NETWORK_BUILD_ID,
        "config": vars(opt),
        "data_manifest": data_manifest,
        "val": val_metrics,
        "test": test_metrics,
    }
    output_path = (
        Path(opt.save_root) / opt.dataset /
        ("evaluation_%s_edge_state_mamba_%s"
         ".json" % (opt.dataset, timestamp))
    )
    write_json(output_path, result)
    print("Evaluation JSON: " + str(output_path))


def main() -> None:
    opt = parse_options()
    validate_options(opt)
    print("network_build=" + NETWORK_BUILD_ID)
    print("train_build=" + TRAIN_BUILD_ID)
    print("data_build=" + DATA_BUILD_ID)
    print("loss_build=" + LOSS_BUILD_ID)
    print("initialization=random_from_scratch pretrained=False")

    train_pairs, val_pairs, data_manifest = prepare_train_val(opt)
    print("Data protocol:")
    print(json.dumps(data_manifest, indent=2, ensure_ascii=False))
    if opt.data_check_only:
        print(
            "Fast filename pairing/count check completed. "
            "Cross-split content hashing and test inspection were skipped."
        )
        return

    if opt.require_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required by this configuration")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(opt.amp and device.type == "cuda")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if opt.evaluate_checkpoint:
        evaluate_checkpoint_only(
            opt, val_pairs, data_manifest, device, timestamp
        )
        return
    run_results = []

    for run_index, seed in enumerate(opt.seeds[:opt.runs], start=1):
        set_seed(seed, opt.deterministic)
        train_loader = build_loader(
            train_pairs, opt.batchsize, opt.img_size, "train", opt.color_mode,
            augmentation=opt.augmentation,
            photometric_augmentation=opt.photometric_augmentation,
            normalization=opt.normalization,
            mask_threshold=opt.mask_threshold,
            shuffle=True,
            num_workers=opt.num_workers,
            pin_memory=device.type == "cuda",
            seed=seed,
            drop_last=opt.train_drop_last,
        )
        val_loader = build_loader(
            val_pairs, opt.test_batchsize, opt.img_size, "val", opt.color_mode,
            augmentation=False,
            photometric_augmentation=False,
            normalization=opt.normalization,
            mask_threshold=opt.mask_threshold,
            shuffle=False,
            num_workers=opt.num_workers,
            pin_memory=device.type == "cuda",
            seed=seed,
            drop_last=False,
        )

        model = build_model(opt).to(device)
        total_parameters = sum(
            parameter.numel() for parameter in model.parameters()
        )
        trainable_parameters = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )
        if total_parameters != trainable_parameters:
            raise RuntimeError(
                "from-scratch mode requires every parameter to be trainable"
            )

        optimizer, optimizer_metadata = build_optimizer(model, opt)
        scales_per_batch = (
            len(opt.size_rates)
            if opt.multiscale and opt.multiscale_mode == "all"
            else 1
        )
        updates_per_epoch = len(train_loader) * scales_per_batch
        scheduler, scheduler_metadata = build_scheduler(
            optimizer, opt, updates_per_epoch
        )
        scaler = torch.cuda.amp.GradScaler(
            enabled=amp_enabled,
            init_scale=opt.amp_init_scale,
            growth_interval=opt.amp_growth_interval,
        )
        ema = ModelEMA(model, decay=opt.ema_decay)

        run_id = "EdgeStateMamba_%s_seed%d_run%d_%s" % (
            opt.dataset, seed, run_index, timestamp
        )
        run_dir = Path(opt.save_root) / opt.dataset / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        best_path = run_dir / (run_id + "-best.pth")
        last_path = run_dir / (run_id + "-last.pth")
        log_path = Path(opt.log_root) / opt.dataset / (run_id + ".log")
        configure_logging(log_path)

        print(
            "\nRun %d/%d seed=%d device=%s amp=%s params=%d "
            "trainable=%d pretrained=0 selection=EMA"
            % (
                run_index, opt.runs, seed, device, amp_enabled,
                total_parameters, trainable_parameters,
            )
        )
        print("optimizer=" + str(optimizer_metadata))
        print("scheduler=" + str(scheduler_metadata))
        logging.info("Config: %s", vars(opt))
        logging.info("Data: %s", data_manifest)
        logging.info("Optimizer: %s", optimizer_metadata)
        logging.info("Scheduler: %s", scheduler_metadata)

        best_metrics: Optional[dict] = None
        best_epoch = 0
        history = []
        total_nonfinite_skips = 0
        total_amp_fp32_recoveries = 0
        train_start = time.time()
        for epoch in range(1, opt.epochs + 1):
            mean_loss, diagnostics = train_one_epoch(
                train_loader, model, optimizer, scheduler, scaler, ema,
                epoch, opt, device
            )
            total_nonfinite_skips += int(diagnostics["skipped_steps"])
            total_amp_fp32_recoveries += int(
                diagnostics["amp_fp32_recoveries"]
            )
            if total_nonfinite_skips > opt.max_nonfinite_skips_total:
                raise FloatingPointError(
                    "total unrecovered non-finite update skips exceeded %d"
                    % opt.max_nonfinite_skips_total
                )
            # Use EMA parameters for validation selection and final evaluation.
            val_metrics = evaluate(val_loader, ema.ema, opt, device)
            improved = (
                best_metrics is None
                or selection_score(val_metrics) > selection_score(best_metrics)
            )
            if improved:
                old_best = None if best_metrics is None else best_metrics["dice"]
                best_metrics = dict(val_metrics)
                best_epoch = epoch

            save_checkpoint(
                last_path, ema.ema, model, optimizer, scheduler, scaler, ema,
                epoch, seed, val_metrics, opt
            )
            if improved:
                save_checkpoint(
                    best_path, ema.ema, model, optimizer, scheduler, scaler,
                    ema,
                    epoch, seed, val_metrics, opt
                )
                print(
                    "Best Val updated: %s -> %.6f"
                    % (
                        "none" if old_best is None else "%.6f" % old_best,
                        val_metrics["dice"],
                    )
                )

            record = {
                "epoch": epoch,
                "train_loss": mean_loss,
                "val": val_metrics,
                "diagnostics": diagnostics,
                "lr_after_epoch": optimizer.param_groups[0]["lr"],
            }
            history.append(record)
            message = (
                "Epoch %03d: train=%.4f EMA-Val %s EdgeState=%s"
                % (
                    epoch, mean_loss, format_metrics(val_metrics),
                    diagnostics["edge_state"],
                )
            )
            print(message)
            logging.info(message)

        run_results.append({
            "run": run_index,
            "seed": seed,
            "best_epoch": best_epoch,
            "best_val": best_metrics,
            "best_checkpoint": str(best_path),
            "parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "pretrained_parameters": 0,
            "selection_model": "in_run_ema",
            "ema_updates": ema.updates,
            "total_amp_fp32_recoveries": total_amp_fp32_recoveries,
            "total_nonfinite_skips": total_nonfinite_skips,
            "optimizer": optimizer_metadata,
            "scheduler": scheduler_metadata,
            "history": history,
            "time_seconds": time.time() - train_start,
            "test": None,
        })

    # Test is discovered only after every run has fixed its best checkpoint.
    test_count = None
    if not opt.smoke:
        test_pairs = discover_test(opt)
        test_count = len(test_pairs)
        for result in run_results:
            seed = int(result["seed"])
            test_loader = build_loader(
                test_pairs, opt.test_batchsize, opt.img_size,
                "test", opt.color_mode,
                augmentation=False,
                photometric_augmentation=False,
                normalization=opt.normalization,
                mask_threshold=opt.mask_threshold,
                shuffle=False,
                num_workers=opt.num_workers,
                pin_memory=device.type == "cuda",
                seed=seed,
                drop_last=False,
            )
            model = build_model(opt).to(device)
            checkpoint = load_checkpoint(
                Path(result["best_checkpoint"]), device
            )
            model.load_state_dict(checkpoint["model"], strict=True)
            test_metrics = evaluate(test_loader, model, opt, device)
            result["test"] = test_metrics
            print(
                "Final %s seed=%d: %s"
                % (opt.dataset, seed, format_metrics(test_metrics))
            )
    else:
        print("Runs completed without inspecting or reading the test split.")

    data_manifest["test_count"] = test_count
    data_manifest["test_split_inspected"] = not opt.smoke
    test_values = [
        result["test"] for result in run_results if result["test"] is not None
    ]
    aggregate = None
    reference_comparison = None
    if test_values:
        aggregate = aggregate_metric_dicts(test_values)
        print("\n%d-run %s test summary:" % (len(test_values), opt.dataset))
        print(
            "%s: %s"
            % (
                opt.dataset,
                " | ".join(
                    "%s=%.4f+/-%.4f" % (
                        name,
                        aggregate[name]["mean"],
                        aggregate[name]["std"],
                    )
                    for name in METRIC_NAMES
                ),
            )
        )
        if opt.reference_dice is not None:
            dice_delta = (
                aggregate["dice"]["mean"] - float(opt.reference_dice)
            )
            reference_comparison = {
                "metric": "test_dice_5run_mean",
                "reference_dice": float(opt.reference_dice),
                "observed_dice": aggregate["dice"]["mean"],
                "absolute_delta": dice_delta,
                "percentage_point_delta": 100.0 * dice_delta,
                "exceeds_reference": bool(dice_delta > 0.0),
                "five_run_complete": len(test_values) == 5,
            }
            print(
                "Reference Dice %.4f | delta=%+.4f (%+.2f points) | %s"
                % (
                    opt.reference_dice,
                    dice_delta,
                    100.0 * dice_delta,
                    "PASS" if dice_delta > 0.0 else "NOT PASS",
                )
            )

    summary = {
        "experiment": "EdgeStateMamba training",
        "timestamp": timestamp,
        "network_build": NETWORK_BUILD_ID,
        "train_build": TRAIN_BUILD_ID,
        "data_build": DATA_BUILD_ID,
        "loss_build": LOSS_BUILD_ID,
        "initialization": "random_from_scratch",
        "pretrained": False,
        "config": vars(opt),
        "data_manifest": data_manifest,
        "runs": run_results,
        "aggregate": aggregate,
        "reference_comparison": reference_comparison,
    }
    summary_path = (
        Path(opt.save_root) / opt.dataset /
        ("summary_%s_edge_state_mamba_%s.json"
         % (opt.dataset, timestamp))
    )
    write_json(summary_path, summary)
    print("Summary JSON: " + str(summary_path))


if __name__ == "__main__":
    main()
