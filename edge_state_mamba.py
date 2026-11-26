"""EdgeStateMamba segmentation network.

A multi-kernel convolutional encoder-decoder uses a four-direction state scan
at H/16. A supervised multi-scale edge prior modulates state retention,
reducing retention near predicted boundaries.

The scan is implemented in PyTorch and is Mamba-inspired; it does not use
the mamba-ssm selective-scan operator. The forward pass returns segmentation
and low-resolution edge logits.
"""

from __future__ import annotations

from contextlib import nullcontext
from typing import Dict, List, Sequence

import torch
from torch import nn
import torch.nn.functional as F


BUILD_ID = "edge_state_mamba"
__all__ = ["BUILD_ID", "EdgeStateMambaBlock", "MK_UNet"]


def gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a


def _group_count(channels: int, maximum: int = 8) -> int:
    groups = min(maximum, channels)
    while channels % groups != 0:
        groups -= 1
    return max(1, groups)


def _init_weights(module: nn.Module) -> None:
    """Initialize convolution and normalization parameters."""
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _fp32_island(x: torch.Tensor):
    if x.is_cuda:
        return torch.cuda.amp.autocast(enabled=False)
    return nullcontext()


def act_layer(name: str, inplace: bool = False) -> nn.Module:
    name = name.lower()
    if name == "relu":
        return nn.ReLU(inplace=inplace)
    if name == "relu6":
        return nn.ReLU6(inplace=inplace)
    if name == "gelu":
        return nn.GELU()
    raise ValueError("unsupported activation: " + name)


def channel_shuffle(x: torch.Tensor, groups: int) -> torch.Tensor:
    batch, channels, height, width = x.shape
    if channels % groups != 0:
        raise ValueError("channel count must be divisible by shuffle groups")
    x = x.view(batch, groups, channels // groups, height, width)
    x = x.transpose(1, 2).contiguous()
    return x.view(batch, channels, height, width)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, ratio: int = 16) -> None:
        super().__init__()
        reduced = max(1, channels // min(channels, ratio))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(channels, reduced, 1, bias=False)
        self.fc2 = nn.Conv2d(reduced, channels, 1, bias=False)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = self.fc2(self.activation(self.fc1(self.avg_pool(x))))
        maximum = self.fc2(self.activation(self.fc1(self.max_pool(x))))
        return torch.sigmoid(average + maximum)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        if kernel_size not in (3, 7, 11):
            raise ValueError("spatial attention kernel must be 3, 7, or 11")
        self.conv = nn.Conv2d(
            2, 1, kernel_size, padding=kernel_size // 2, bias=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        return torch.sigmoid(self.conv(torch.cat([average, maximum], dim=1)))


class GroupedAttentionGate(nn.Module):
    """Grouped attention gate for decoder and skip features."""

    def __init__(self, f_g: int, f_l: int, f_int: int,
                 kernel_size: int = 3, groups: int = 1) -> None:
        super().__init__()
        if kernel_size == 1:
            groups = 1
        self.w_g = nn.Sequential(
            nn.Conv2d(
                f_g, f_int, kernel_size, padding=kernel_size // 2,
                groups=groups, bias=True,
            ),
            nn.BatchNorm2d(f_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(
                f_l, f_int, kernel_size, padding=kernel_size // 2,
                groups=groups, bias=True,
            ),
            nn.BatchNorm2d(f_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(f_int, 1, 1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        gate = self.psi(self.activation(self.w_g(g) + self.w_x(x)))
        return x * gate


class MultiKernelDepthwiseConv(nn.Module):
    def __init__(self, channels: int, kernel_sizes: Sequence[int],
                 stride: int, activation: str = "relu6") -> None:
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    channels, channels, kernel_size, stride,
                    kernel_size // 2, groups=channels, bias=False,
                ),
                nn.BatchNorm2d(channels),
                act_layer(activation, inplace=True),
            )
            for kernel_size in kernel_sizes
        ])

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        return [branch(x) for branch in self.branches]


class MultiKernelInvertedResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int,
                 expansion_factor: int = 2,
                 kernel_sizes: Sequence[int] = (1, 3, 5),
                 activation: str = "relu6") -> None:
        super().__init__()
        if stride not in (1, 2):
            raise ValueError("stride must be 1 or 2")
        expanded = int(in_channels * expansion_factor)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_skip = stride == 1
        self.expand = nn.Sequential(
            nn.Conv2d(in_channels, expanded, 1, bias=False),
            nn.BatchNorm2d(expanded),
            act_layer(activation, inplace=True),
        )
        self.depthwise = MultiKernelDepthwiseConv(
            expanded, kernel_sizes, stride, activation
        )
        self.project = nn.Sequential(
            nn.Conv2d(expanded, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.identity = None
        if self.use_skip and in_channels != out_channels:
            self.identity = nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expanded = self.expand(x)
        merged = torch.stack(self.depthwise(expanded), dim=0).sum(dim=0)
        merged = channel_shuffle(
            merged, gcd(merged.shape[1], self.out_channels)
        )
        output = self.project(merged)
        if self.use_skip:
            identity = x if self.identity is None else self.identity(x)
            output = output + identity
        return output


def mk_irb_bottleneck(in_channels: int, out_channels: int, depth: int,
                      stride: int, expansion_factor: int = 2,
                      kernel_sizes: Sequence[int] = (1, 3, 5)
                      ) -> nn.Sequential:
    blocks = [
        MultiKernelInvertedResidualBlock(
            in_channels, out_channels, stride, expansion_factor, kernel_sizes
        )
    ]
    for _ in range(1, depth):
        blocks.append(
            MultiKernelInvertedResidualBlock(
                out_channels, out_channels, 1,
                expansion_factor, kernel_sizes
            )
        )
    return nn.Sequential(*blocks)


class FeatureEdgeProjection(nn.Module):
    """Extract local high-frequency structure before channel projection."""

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.project = nn.Conv2d(
            in_channels, hidden_channels, 1, bias=False
        )
        self.norm = nn.GroupNorm(
            _group_count(hidden_channels), hidden_channels
        )
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        local_mean = F.avg_pool2d(x, 3, stride=1, padding=1)
        detail = torch.abs(x - local_mean)
        return self.activation(self.norm(self.project(detail)))


class MultiScaleEdgePrior(nn.Module):
    """Fuse encoder detail at H/2, H/4, H/8, and H/16 into one prior."""

    def __init__(self, channels: Sequence[int], hidden_channels: int = 8
                 ) -> None:
        super().__init__()
        if len(channels) != 4:
            raise ValueError("edge prior requires four encoder channel counts")
        self.projections = nn.ModuleList([
            FeatureEdgeProjection(value, hidden_channels)
            for value in channels
        ])
        fused_channels = hidden_channels * len(channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(
                fused_channels, fused_channels, 3, padding=1,
                groups=fused_channels, bias=False,
            ),
            nn.GroupNorm(_group_count(fused_channels), fused_channels),
            nn.GELU(),
            nn.Conv2d(fused_channels, 1, 1, bias=True),
        )

    def forward(self, features: Sequence[torch.Tensor],
                target_size: Sequence[int]) -> torch.Tensor:
        if len(features) != len(self.projections):
            raise ValueError("edge prior received an invalid feature pyramid")
        projected = []
        for feature, projection in zip(features, self.projections):
            detail = projection(feature)
            if detail.shape[-2:] != tuple(target_size):
                detail = F.adaptive_max_pool2d(detail, target_size)
            projected.append(detail)
        return self.fuse(torch.cat(projected, dim=1))


class EdgeStateMambaBlock(nn.Module):
    """Four-direction state scan with boundary-conditioned retention.

    With edge_scale=0 the recurrence uses spatially constant retention
    and an unnormalised input term:

        retention = clamp(sigmoid(alpha), 0.05, 0.95)
        state_t = retention * state_(t-1) + value_t

    Once the supervised edge prior is warm, a positive bounded mixture reduces
    retention near boundaries.  This attenuates state propagation
    across predicted boundaries.
    """

    def __init__(self, dim: int, maximum_edge_mix: float = 0.50) -> None:
        super().__init__()
        if not 0.0 < maximum_edge_mix < 1.0:
            raise ValueError("maximum_edge_mix must lie in (0, 1)")
        self.maximum_edge_mix = float(maximum_edge_mix)
        self.norm = nn.BatchNorm2d(dim)
        self.in_proj = nn.Conv2d(dim, dim * 2, 1)
        self.dwconv = nn.Conv2d(
            dim * 2, dim * 2, 3, padding=1, groups=dim * 2
        )
        self.out_proj = nn.Conv2d(dim, dim, 1)
        self.activation = nn.GELU()
        self.alpha_h = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.9)
        self.alpha_v = nn.Parameter(torch.ones(1, dim, 1, 1) * 0.9)
        self.edge_mix_h_raw = nn.Parameter(
            torch.ones(1, dim, 1, 1) * -2.0
        )
        self.edge_mix_v_raw = nn.Parameter(
            torch.ones(1, dim, 1, 1) * -2.0
        )
        self.gamma = nn.Parameter(torch.ones(dim) * 1e-3)
        self.register_buffer(
            "edge_scale", torch.tensor(0.0), persistent=False
        )

    def set_edge_scale(self, value: float) -> None:
        if getattr(self, "disable_edge_conditioning", False):
            value = 0.0
        self.edge_scale.fill_(float(max(0.0, min(1.0, value))))

    def edge_mixtures(self) -> List[torch.Tensor]:
        return [
            self.maximum_edge_mix * torch.sigmoid(self.edge_mix_h_raw),
            self.maximum_edge_mix * torch.sigmoid(self.edge_mix_v_raw),
        ]

    @staticmethod
    def _scan_lr(x: torch.Tensor,
                 retention: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = x.shape
        state = x.new_zeros(batch, channels, height)
        outputs = []
        for index in range(width):
            current_retention = retention[:, :, :, index]
            state = (
                current_retention * state + x[:, :, :, index]
            )
            outputs.append(state.unsqueeze(-1))
        return torch.cat(outputs, dim=-1)

    def _scan_rl(self, x: torch.Tensor,
                 retention: torch.Tensor) -> torch.Tensor:
        output = self._scan_lr(
            torch.flip(x, dims=[-1]),
            torch.flip(retention, dims=[-1]),
        )
        return torch.flip(output, dims=[-1])

    def _scan_tb(self, x: torch.Tensor,
                 retention: torch.Tensor) -> torch.Tensor:
        output = self._scan_lr(
            x.transpose(2, 3), retention.transpose(2, 3)
        )
        return output.transpose(2, 3)

    def _scan_bt(self, x: torch.Tensor,
                 retention: torch.Tensor) -> torch.Tensor:
        output = self._scan_tb(
            torch.flip(x, dims=[-2]),
            torch.flip(retention, dims=[-2]),
        )
        return torch.flip(output, dims=[-2])

    def forward(self, x: torch.Tensor,
                edge_probability: torch.Tensor) -> torch.Tensor:
        if edge_probability.shape[1] != 1:
            raise ValueError("edge prior must contain one channel")
        if edge_probability.shape[-2:] != x.shape[-2:]:
            raise ValueError("edge prior and Mamba feature sizes differ")
        identity = x
        projected = self.dwconv(self.in_proj(self.norm(x)))
        scan_feature, input_gate = torch.chunk(projected, 2, dim=1)
        with _fp32_island(scan_feature):
            scan_feature = scan_feature.float()
            input_gate = input_gate.float()
            edge = edge_probability.float().clamp(0.0, 1.0)
            scale = self.edge_scale.float()
            mix_h, mix_v = [value.float() for value in self.edge_mixtures()]
            base_h = torch.sigmoid(self.alpha_h.float())
            base_v = torch.sigmoid(self.alpha_v.float())
            retention_h = (
                base_h * (1.0 - scale * mix_h * edge)
            ).clamp(0.05, 0.95)
            retention_v = (
                base_v * (1.0 - scale * mix_v * edge)
            ).clamp(0.05, 0.95)
            left = self._scan_lr(scan_feature, retention_h)
            right = self._scan_rl(scan_feature, retention_h)
            top = self._scan_tb(scan_feature, retention_v)
            bottom = self._scan_bt(scan_feature, retention_v)
            output = self.activation((left + right + top + bottom) / 4.0)
            output = output * torch.sigmoid(input_gate)
            output = self.out_proj(output)
            output = self.gamma.float().view(1, -1, 1, 1) * output
        return identity + output.to(dtype=identity.dtype)


class MK_UNet(nn.Module):
    """Multi-kernel encoder-decoder with an edge-conditioned state scan."""

    def __init__(self, num_classes: int = 1, in_channels: int = 3,
                 channels: Sequence[int] = (16, 32, 64, 96, 160),
                 depths: Sequence[int] = (1, 1, 1, 1, 1),
                 kernel_sizes: Sequence[int] = (1, 3, 5),
                 expansion_factor: int = 2, gag_kernel: int = 3,
                 edge_hidden_channels: int = 8,
                 maximum_edge_mix: float = 0.50) -> None:
        super().__init__()
        if len(channels) != 5 or len(depths) != 5:
            raise ValueError("channels and depths must contain five values")
        self.in_channels = int(in_channels)

        self.encoder1 = mk_irb_bottleneck(
            in_channels, channels[0], depths[0], 1,
            expansion_factor, kernel_sizes
        )
        self.encoder2 = mk_irb_bottleneck(
            channels[0], channels[1], depths[1], 1,
            expansion_factor, kernel_sizes
        )
        self.encoder3 = mk_irb_bottleneck(
            channels[1], channels[2], depths[2], 1,
            expansion_factor, kernel_sizes
        )
        self.encoder4 = mk_irb_bottleneck(
            channels[2], channels[3], depths[3], 1,
            expansion_factor, kernel_sizes
        )
        self.edge_prior = MultiScaleEdgePrior(
            channels[:4], hidden_channels=edge_hidden_channels
        )
        self.mamba4 = EdgeStateMambaBlock(
            channels[3], maximum_edge_mix=maximum_edge_mix
        )
        self.encoder5 = mk_irb_bottleneck(
            channels[3], channels[4], depths[4], 1,
            expansion_factor, kernel_sizes
        )

        self.ag1 = GroupedAttentionGate(
            channels[3], channels[3], channels[3] // 2,
            gag_kernel, channels[3] // 2
        )
        self.ag2 = GroupedAttentionGate(
            channels[2], channels[2], channels[2] // 2,
            gag_kernel, channels[2] // 2
        )
        self.ag3 = GroupedAttentionGate(
            channels[1], channels[1], channels[1] // 2,
            gag_kernel, channels[1] // 2
        )
        self.ag4 = GroupedAttentionGate(
            channels[0], channels[0], channels[0] // 2,
            gag_kernel, channels[0] // 2
        )

        self.decoder1 = mk_irb_bottleneck(
            channels[4], channels[3], 1, 1,
            expansion_factor, kernel_sizes
        )
        self.decoder2 = mk_irb_bottleneck(
            channels[3], channels[2], 1, 1,
            expansion_factor, kernel_sizes
        )
        self.decoder3 = mk_irb_bottleneck(
            channels[2], channels[1], 1, 1,
            expansion_factor, kernel_sizes
        )
        self.decoder4 = mk_irb_bottleneck(
            channels[1], channels[0], 1, 1,
            expansion_factor, kernel_sizes
        )
        self.decoder5 = mk_irb_bottleneck(
            channels[0], channels[0], 1, 1,
            expansion_factor, kernel_sizes
        )

        self.ca1 = ChannelAttention(channels[4], ratio=16)
        self.ca2 = ChannelAttention(channels[3], ratio=16)
        self.ca3 = ChannelAttention(channels[2], ratio=16)
        self.ca4 = ChannelAttention(channels[1], ratio=8)
        self.ca5 = ChannelAttention(channels[0], ratio=4)
        self.sa = SpatialAttention()

        self.out = nn.Conv2d(channels[0], num_classes, 1)
        self.apply(_init_weights)
        nn.init.constant_(self.mamba4.edge_mix_h_raw, -2.0)
        nn.init.constant_(self.mamba4.edge_mix_v_raw, -2.0)

    def set_edge_scale(self, value: float) -> None:
        self.mamba4.set_edge_scale(value)

    @torch.no_grad()
    def edge_diagnostics(self) -> Dict[str, object]:
        mix_h, mix_v = self.mamba4.edge_mixtures()
        return {
            "edge_scale": float(self.mamba4.edge_scale.item()),
            "edge_mix_h_mean": float(mix_h.mean().item()),
            "edge_mix_h_min": float(mix_h.min().item()),
            "edge_mix_h_max": float(mix_h.max().item()),
            "edge_mix_v_mean": float(mix_v.mean().item()),
            "edge_mix_v_min": float(mix_v.min().item()),
            "edge_mix_v_max": float(mix_v.max().item()),
            "mamba_gamma_abs_mean": float(
                self.mamba4.gamma.abs().mean().item()
            ),
        }

    def _prepare_decoder(self, x: torch.Tensor, decoder: nn.Module,
                         attention: nn.Module,
                         target_size: Sequence[int]) -> torch.Tensor:
        x = attention(x) * x
        x = self.sa(x) * x
        x = decoder(x)
        x = F.interpolate(
            x, size=target_size, mode="bilinear", align_corners=False
        )
        return F.relu(x, inplace=False)

    def _decode_local(self, x: torch.Tensor, decoder: nn.Module,
                      attention: nn.Module, skip: torch.Tensor,
                      gate: GroupedAttentionGate) -> torch.Tensor:
        decoder_feature = self._prepare_decoder(
            x, decoder, attention, skip.shape[-2:]
        )
        return decoder_feature + gate(g=decoder_feature, x=skip)

    def forward(self, x: torch.Tensor) -> Dict[str, object]:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(
                "expected input [B, %d, H, W], received %s"
                % (self.in_channels, tuple(x.shape))
            )

        t1 = F.max_pool2d(self.encoder1(x), 2, 2)       # H/2
        t2 = F.max_pool2d(self.encoder2(t1), 2, 2)      # H/4
        t3 = F.max_pool2d(self.encoder3(t2), 2, 2)      # H/8
        t4_pre = F.max_pool2d(self.encoder4(t3), 2, 2)  # H/16
        edge_logit = self.edge_prior(
            (t1, t2, t3, t4_pre), t4_pre.shape[-2:]
        )
        t4 = self.mamba4(t4_pre, torch.sigmoid(edge_logit))
        output = F.max_pool2d(self.encoder5(t4), 2, 2)  # H/32

        output = self._decode_local(
            output, self.decoder1, self.ca1, t4, self.ag1
        )
        output = self._decode_local(
            output, self.decoder2, self.ca2, t3, self.ag2
        )
        output = self._decode_local(
            output, self.decoder3, self.ca3, t2, self.ag3
        )
        output = self._decode_local(
            output, self.decoder4, self.ca4, t1, self.ag4
        )

        output = self.ca5(output) * output
        output = self.sa(output) * output
        output = F.relu(self.decoder5(output), inplace=False)
        output = F.interpolate(
            output, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        return {"seg": self.out(output), "edge": edge_logit}


if __name__ == "__main__":
    print("build=" + BUILD_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device=" + str(device))
    for input_channels in (3, 1):
        model = MK_UNet(in_channels=input_channels).to(device)
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(
            parameter.numel() for parameter in model.parameters()
            if parameter.requires_grad
        )
        sample = torch.randn(
            1, input_channels, 352, 352, device=device
        )
        model.train()
        with torch.no_grad():
            train_output = model(sample)
        model.eval()
        with torch.no_grad():
            feature = torch.randn(1, 96, 22, 22, device=device)
            model.set_edge_scale(0.0)
            fallback_a = model.mamba4(
                feature, torch.zeros(1, 1, 22, 22, device=device)
            )
            fallback_b = model.mamba4(
                feature, torch.ones(1, 1, 22, 22, device=device)
            )
        difference = (fallback_a - fallback_b).abs().max().item()
        shapes = {
            "seg": tuple(train_output["seg"].shape),
            "edge": tuple(train_output["edge"].shape),
        }
        print(
            "in_channels=%d params=%d trainable=%d pretrained=0 shapes=%s"
            % (input_channels, total, trainable, shapes)
        )
        print("edge_scale_zero_fallback_max_abs_diff=%.8e" % difference)
