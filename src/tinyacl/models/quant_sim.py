"""PTQ weight/activation quantization (INT8 / INT4) and fixed-point arithmetic simulators.

Simulates:
1. Symmetric per-channel weight quantization (INT8 / INT4) + asymmetric activation quantization
   matching CMSIS-NN / TFLite Micro deployment semantics.
2. Fixed-point / mixed-precision state arithmetic (FP32, FP16, Q31, Q15, BFP16) for LowRank-QRLS.
"""

from __future__ import annotations

import copy
from typing import Optional

import torch
import torch.nn as nn


def symmetric_per_channel_quantize(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric per-output-channel fake quantization for Conv2d / Linear weights."""
    if bits >= 32:
        return w
    qmax = (1 << (bits - 1)) - 1
    qmin = -qmax
    reduce_dims = tuple(range(1, w.ndim))
    max_val = w.detach().abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-8)
    scale = max_val / float(qmax)
    q = torch.clamp(torch.round(w / scale), qmin, qmax)
    return q * scale


def asymmetric_tensor_quantize(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Asymmetric per-tensor fake quantization for activations (uint8/int8 range)."""
    if bits >= 32:
        return x
    qmin = -(1 << (bits - 1))
    qmax = (1 << (bits - 1)) - 1
    x_min = x.detach().min()
    x_max = x.detach().max()
    scale = ((x_max - x_min) / float(qmax - qmin)).clamp(min=1e-8)
    zp = torch.clamp(torch.round(qmin - x_min / scale), qmin, qmax)
    q = torch.clamp(torch.round(x / scale + zp), qmin, qmax)
    return (q - zp) * scale


def fake_quantize_model_weights(model: nn.Module, weight_bits: int = 8) -> nn.Module:
    """Return a deep-copied model with Conv/Linear backbone weights quantized to `weight_bits`."""
    q_model = copy.deepcopy(model)
    if weight_bits >= 32:
        return q_model
    with torch.no_grad():
        for name, mod in q_model.named_modules():
            if isinstance(mod, (nn.Conv2d, nn.Linear)) and name != "fc":
                mod.weight.copy_(symmetric_per_channel_quantize(mod.weight, bits=weight_bits))
    return q_model


class QuantizedFeatureExtractor(nn.Module):
    """Wraps a frozen backbone with PTQ weight quantization and calibrated activation quantization."""

    def __init__(
        self,
        backbone: nn.Module,
        weight_bits: int = 8,
        act_bits: int = 8,
        l2_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = fake_quantize_model_weights(backbone, weight_bits=weight_bits)
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.weight_bits = weight_bits
        self.act_bits = act_bits
        self.l2_normalize = l2_normalize
        self.feat_dim = int(backbone.feat_dim)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.act_bits < 32:
            x = asymmetric_tensor_quantize(x, bits=self.act_bits)
        feat = self.backbone.extract_features(x)
        if self.act_bits < 32:
            feat = asymmetric_tensor_quantize(feat, bits=self.act_bits)
        if self.l2_normalize:
            feat = torch.nn.functional.normalize(feat, p=2, dim=1)
        return feat


def quantize_tensor_fixed_point(
    x: torch.Tensor,
    precision: str = "fp32",
    block_dim: Optional[int] = None,
) -> torch.Tensor:
    """Simulate MCU fixed-point / reduced-precision storage & arithmetic on a tensor.

    Supported precisions:
      - 'fp32': IEEE-754 float32 (no degradation)
      - 'fp16': IEEE-754 float16 round-trip
      - 'q31':  32-bit signed fixed-point (scaled per-tensor to max abs)
      - 'q15':  16-bit signed fixed-point (scaled per-tensor to max abs, CMSIS-DSP q15_t)
      - 'bfp16': 16-bit Block Floating-Point (shared exponent per row/block, 15-bit mantissa)
    """
    p = precision.lower()
    if p == "fp32":
        return x.float()
    if p == "fp16":
        return x.to(torch.float16).to(torch.float32)
    if p == "q31":
        qmax = float((1 << 31) - 1)
        scale = x.detach().abs().max().clamp(min=1e-12) / qmax
        return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    if p == "q15":
        qmax = float((1 << 15) - 1)
        scale = x.detach().abs().max().clamp(min=1e-12) / qmax
        return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    if p == "bfp16":
        qmax = float((1 << 15) - 1)
        if x.ndim >= 2:
            dim = -1 if block_dim is None else block_dim
            max_abs = x.detach().abs().amax(dim=dim, keepdim=True).clamp(min=1e-12)
        else:
            max_abs = x.detach().abs().max().clamp(min=1e-12)
        # Power-of-two shared exponent (bit-shift friendly on Cortex-M)
        exp = torch.ceil(torch.log2(max_abs))
        scale = torch.pow(2.0, exp) / qmax
        return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale
    raise ValueError(f"Unsupported fixed-point precision: {precision}")


class FixedPointQuantizer:
    """Stateful wrapper for consistent fixed-point rounding inside LowRank-QRLS."""

    def __init__(self, precision: str = "fp32") -> None:
        self.precision = precision.lower()

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return quantize_tensor_fixed_point(x, precision=self.precision)
