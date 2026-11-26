"""Dataset-free numerical checks for EdgeStateMamba.

Check the state recurrence, edge-conditioning fallback, output shapes,
trainable parameters, and finite forward and backward computations.
"""

from __future__ import annotations


import torch

from losses import compute_total_loss
from edge_state_mamba import (
    BUILD_ID,
    EdgeStateMambaBlock,
    MK_UNet,
)


def check_recurrence() -> None:
    value = torch.ones(1, 1, 1, 3)
    retention = torch.full_like(value, 0.5)
    result = EdgeStateMambaBlock._scan_lr(value, retention)
    expected = torch.tensor([1.0, 1.5, 1.75]).reshape(1, 1, 1, 3)
    assert torch.equal(result, expected), (
        "state recurrence differs from the expected retention update"
    )
    print("scan_recurrence_exact=True values=%s" % result.flatten().tolist())


def check_network(in_channels: int, device: torch.device) -> None:
    torch.manual_seed(7 + in_channels)
    model = MK_UNet(in_channels=in_channels).to(device)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )
    assert total == trainable
    assert total < 400_000, "network is no longer lightweight"

    model.eval()
    feature = torch.randn(1, 96, 4, 4, device=device)
    zero_edge = torch.zeros(1, 1, 4, 4, device=device)
    one_edge = torch.ones(1, 1, 4, 4, device=device)
    model.set_edge_scale(0.0)
    with torch.no_grad():
        fallback_a = model.mamba4(feature, zero_edge)
        fallback_b = model.mamba4(feature, one_edge)
    fallback_difference = float((fallback_a - fallback_b).abs().max().item())
    assert fallback_difference == 0.0

    model.train()
    model.set_edge_scale(1.0)
    image = torch.randn(2, in_channels, 64, 64, device=device)
    mask = (torch.rand(2, 1, 64, 64, device=device) > 0.7).float()
    output = model(image)
    assert set(output) == {"seg", "edge"}
    assert output["seg"].shape == (2, 1, 64, 64)
    assert output["edge"].shape == (2, 1, 4, 4)
    assert torch.isfinite(output["seg"]).all()
    assert torch.isfinite(output["edge"]).all()
    loss, parts = compute_total_loss(output, mask)
    assert torch.isfinite(loss)
    loss.backward()
    failures = [
        name for name, parameter in model.named_parameters()
        if parameter.grad is not None
        and not torch.isfinite(parameter.grad).all()
    ]
    assert not failures, "non-finite gradients: %s" % failures[:8]
    print(
        "in_channels=%d params=%d trainable=%d seg=%s edge=%s "
        "loss=%.6f fallback_diff=%.1e"
        % (
            in_channels, total, trainable,
            tuple(output["seg"].shape), tuple(output["edge"].shape),
            float(parts["total"].detach().item()), fallback_difference,
        )
    )


def main() -> None:
    check_recurrence()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("build=%s device=%s pretrained=0" % (BUILD_ID, device))
    check_network(3, device)
    check_network(1, device)
    print("ALL_SANITY_CHECKS_PASSED")


if __name__ == "__main__":
    main()
