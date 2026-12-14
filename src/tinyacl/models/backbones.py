"""MCU-budgeted lightweight CNN backbones (<256 KB SRAM / <1 MB Flash)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn


class DepthwiseSeparableBlock(nn.Module):
    """Standard CMSIS-NN friendly Depthwise + Pointwise Conv block."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        x = self.act(self.bn2(self.pw(x)))
        return x


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual block (ReLU6 for clean INT8 PTQ)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, expand_ratio: int) -> None:
        super().__init__()
        hidden = int(round(in_ch * expand_ratio))
        self.use_res = stride == 1 and in_ch == out_ch
        layers = []
        if expand_ratio != 1:
            layers.extend([nn.Conv2d(in_ch, hidden, 1, bias=False), nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)])
        layers.extend([
            nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        ])
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        return x + out if self.use_res else out


class TinyConvBackbone(nn.Module):
    """Ultra-compact DS-CNN backbone (~65K params, ~36 KB peak INT8 arena on 32x32).

    Ideal for <128 KB / <256 KB MCU targets (e.g., STM32F446RE / STM32F412ZG).
    """

    def __init__(self, num_classes: int = 10, width_mult: float = 1.0) -> None:
        super().__init__()
        c = lambda v: max(8, int(round(v * width_mult)))
        self.stem = nn.Sequential(
            nn.Conv2d(3, c(24), kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c(24)),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            DepthwiseSeparableBlock(c(24), c(48), stride=2),   # 16x16
            DepthwiseSeparableBlock(c(48), c(64), stride=1),
            DepthwiseSeparableBlock(c(64), c(96), stride=2),   # 8x8
            DepthwiseSeparableBlock(c(96), c(128), stride=1),
            DepthwiseSeparableBlock(c(128), c(160), stride=2), # 4x4
            DepthwiseSeparableBlock(c(160), c(192), stride=1),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = c(192)
        self.fc = nn.Linear(self.feat_dim, num_classes)
        self.estimated_int8_arena_kb = 36.0 * width_mult

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.pool(x).flatten(1)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


class MobileNetV2Tiny(nn.Module):
    """MobileNetV2-w0.35 tailored for CIFAR-scale 32x32 / 96x96 MCU deployment (~240K params)."""

    def __init__(self, num_classes: int = 100, width_mult: float = 0.35) -> None:
        super().__init__()
        c = lambda v: max(8, int(round(v * width_mult)))
        self.stem = nn.Sequential(
            nn.Conv2d(3, c(32), kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c(32)),
            nn.ReLU6(inplace=True),
        )
        cfg = [
            # (expand, out_ch, num_blocks, stride)
            (1, 16, 1, 1),
            (6, 24, 2, 1),
            (6, 32, 3, 2),
            (6, 64, 4, 2),
            (6, 96, 3, 1),
            (6, 160, 3, 2),
            (6, 320, 1, 1),
        ]
        layers = []
        in_ch = c(32)
        for t, out_raw, n, s in cfg:
            out_ch = c(out_raw)
            for i in range(n):
                layers.append(InvertedResidual(in_ch, out_ch, stride=s if i == 0 else 1, expand_ratio=t))
                in_ch = out_ch
        self.blocks = nn.Sequential(*layers)
        self.last_conv = nn.Sequential(
            nn.Conv2d(in_ch, c(512), kernel_size=1, bias=False),
            nn.BatchNorm2d(c(512)),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.feat_dim = c(512)
        self.fc = nn.Linear(self.feat_dim, num_classes)
        self.estimated_int8_arena_kb = 64.0

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.blocks(x)
        x = self.last_conv(x)
        return self.pool(x).flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.extract_features(x))


def count_backbone_params(model: nn.Module) -> int:
    """Count frozen backbone parameters excluding the final linear classification head."""
    return sum(p.numel() for name, p in model.named_parameters() if not name.startswith("fc."))


def build_backbone(name: str, num_classes: int = 10, width_mult: float = 1.0) -> nn.Module:
    key = name.lower()
    if key == "tiny_dscnn":
        return TinyConvBackbone(num_classes=num_classes, width_mult=width_mult)
    if key == "mobilenetv2_tiny":
        return MobileNetV2Tiny(num_classes=num_classes, width_mult=width_mult if width_mult != 1.0 else 0.35)
    raise ValueError(f"Unknown backbone: {name}. Choose 'tiny_dscnn' or 'mobilenetv2_tiny'.")
