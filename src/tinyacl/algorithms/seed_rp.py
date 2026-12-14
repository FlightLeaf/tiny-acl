"""Module A: SeedRP — Zero-Storage Streaming Structured Random Projection.

Supports:
  - 'none':            Direct M = D backbone features (mandatory E0 no-projection baseline!)
  - 'rademacher_seed': Zero-storage Xorshift32 Rademacher {+1, -1} (bit-identical to C99)
  - 'topk_sparse_seed': Wide-M zero-storage Rademacher + Top-k sparse activation (breaks M/D≈1 wall)
  - 'hadamard_seed':   Zero-storage seeded sign-flip + Walsh-Hadamard transform
  - 'gaussian_dense':  RanPAC/GACL dense N(0, 1/d) baseline (stores d * M weights)
"""

from __future__ import annotations

import math
from typing import Literal, Optional

import numpy as np
import torch
import torch.nn as nn


def xorshift32_rademacher_matrix(in_dim: int, out_dim: int, seed: int = 2463534242) -> np.ndarray:
    """Generate a deterministic (in_dim, out_dim) matrix in {-1, +1} via exact uint32 Xorshift32."""
    col_ids = np.arange(1, out_dim + 1, dtype=np.uint32)
    state = (np.uint32(seed) ^ (col_ids * np.uint32(0x9E3779B9))).astype(np.uint32)
    state = np.where(state == 0, np.uint32(0x6D2B79F5), state)

    mat = np.empty((in_dim, out_dim), dtype=np.float32)
    for row in range(in_dim):
        state ^= (state << np.uint32(13))
        state ^= (state >> np.uint32(17))
        state ^= (state << np.uint32(5))
        mat[row] = np.where((state & np.uint32(1)) != 0, 1.0, -1.0)
    return mat


def _fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard Transform along the last dimension (power-of-two length)."""
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"Hadamard dim must be power of 2, got {n}"
    h = 1
    out = x
    while h < n:
        out = out.view(*x.shape[:-1], n // (2 * h), 2, h)
        a = out[..., 0, :]
        b = out[..., 1, :]
        out = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h *= 2
    return out / math.sqrt(float(n))


class SeedRP(nn.Module):
    """Streaming structured random projection supporting TinyACL & E0/E3 ablations."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        proj_type: Literal["none", "rademacher_seed", "topk_sparse_seed", "hadamard_seed", "gaussian_dense"] = "rademacher_seed",
        seed: int = 2463534242,
        activation: Literal["relu", "gelu", "none"] = "relu",
        tile_size: int = 32,
        topk: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.proj_type = proj_type.lower()
        self.out_dim = in_dim if self.proj_type == "none" else out_dim
        self.seed = int(seed)
        self.activation = "none" if self.proj_type == "none" else activation.lower()
        self.tile_size = tile_size
        self.topk = topk if topk is not None else max(16, self.out_dim // 16)
        self.scale = 1.0 / math.sqrt(float(in_dim))

        if self.proj_type in ("rademacher_seed", "topk_sparse_seed"):
            w = torch.from_numpy(xorshift32_rademacher_matrix(in_dim, self.out_dim, seed=self.seed))
            self.register_buffer("proj_matrix", w * self.scale, persistent=False)
        elif self.proj_type == "gaussian_dense":
            g = torch.Generator().manual_seed(self.seed)
            w = torch.randn(in_dim, self.out_dim, generator=g) * self.scale
            self.register_buffer("proj_matrix", w, persistent=True)
        elif self.proj_type == "hadamard_seed":
            pad_dim = 1 << (max(in_dim, self.out_dim) - 1).bit_length()
            self.pad_dim = pad_dim
            signs = torch.from_numpy(xorshift32_rademacher_matrix(1, pad_dim, seed=self.seed)).squeeze(0)
            self.register_buffer("hadamard_signs", signs, persistent=False)
        elif self.proj_type == "none":
            pass
        else:
            raise ValueError(f"Unsupported proj_type: {proj_type}")

    def _apply_act(self, z: torch.Tensor) -> torch.Tensor:
        if self.activation == "relu":
            return torch.relu(z)
        if self.activation == "gelu":
            return torch.nn.functional.gelu(z)
        return z

    def _apply_topk(self, z: torch.Tensor) -> torch.Tensor:
        k = min(int(self.topk), z.shape[-1])
        vals, idx = torch.topk(z, k=k, dim=-1)
        sparse = torch.zeros_like(z)
        sparse.scatter_(-1, idx, vals)
        return sparse

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.proj_type == "none":
            return x
        if self.proj_type in ("rademacher_seed", "gaussian_dense"):
            z = x @ self.proj_matrix.to(device=x.device, dtype=x.dtype)
            return self._apply_act(z)
        if self.proj_type == "topk_sparse_seed":
            z = self._apply_act(x @ self.proj_matrix.to(device=x.device, dtype=x.dtype))
            return self._apply_topk(z)
        if self.proj_type == "hadamard_seed":
            bsz = x.shape[0]
            if x.shape[1] < self.pad_dim:
                padded = torch.zeros(bsz, self.pad_dim, device=x.device, dtype=x.dtype)
                padded[:, : x.shape[1]] = x
            else:
                padded = x[:, : self.pad_dim]
            signed = padded * self.hadamard_signs.to(device=x.device, dtype=x.dtype)
            h = _fwht_last_dim(signed)[:, : self.out_dim]
            return self._apply_act(h)
        raise RuntimeError(f"Unhandled proj_type: {self.proj_type}")
