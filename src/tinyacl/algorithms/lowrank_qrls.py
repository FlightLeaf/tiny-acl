"""Module B: LowRank-QRLS — Numerically Stable Low-Rank Fixed-Point Analytic CL.

Implements four solver backends under one unified API for E2/E3/E4 ablations:
  1. `full_woodbury`:   Classic GACL/RLS recursive inverse update (also demonstrates naive low-bit divergence).
  2. `full_cholesky`:   Exact SPD Gram accumulation + Cholesky solve (FP32 upper bound).
  3. `block_cholesky`:  TinyACL Scheme B1 — M partitioned into G=M/b tiles with SPD Cholesky per block
                        (O(M*b) SRAM, order-invariant, never loses positive definiteness under Q15/FP16).
  4. `lowrank_nystrom`: TinyACL Scheme B2 — Diagonal + Rank-r SVD Sketch (O(M*r) SRAM) + r x r Woodbury Cholesky.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional

import torch
import torch.nn as nn

from tinyacl.models.quant_sim import FixedPointQuantizer


@dataclass
class QRLSConfig:
    feat_dim: int
    num_classes: int
    solver_type: Literal["full_woodbury", "full_cholesky", "block_cholesky", "lowrank_nystrom"] = "block_cholesky"
    state_precision: Literal["fp32", "fp16", "q31", "q15", "bfp16"] = "q15"
    ridge_lambda: float = 1.0
    adaptive_damping: bool = True
    block_size: int = 32
    rank: int = 32
    class_balanced_gain: bool = True  # GACL-inspired exposed-class balancing weight


@dataclass
class StabilityStats:
    max_condition_number: float
    min_eigenvalue: float
    diverged: bool
    num_samples_seen: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "max_condition_number": round(float(self.max_condition_number), 3) if not self.diverged else float("inf"),
            "min_eigenvalue": round(float(self.min_eigenvalue), 6) if not self.diverged else float("nan"),
            "diverged": bool(self.diverged),
            "num_samples_seen": int(self.num_samples_seen),
        }


class LowRankQRLS(nn.Module):
    """Unified Analytic Continual Learning head supporting low-rank & fixed-point simulation."""

    def __init__(self, cfg: QRLSConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.M = cfg.feat_dim
        self.K = cfg.num_classes
        self.quant = FixedPointQuantizer(cfg.state_precision)
        self.num_samples_seen = 0
        self.diverged = False
        self.last_cond = 1.0
        self.last_min_eig = cfg.ridge_lambda

        self.register_buffer("class_counts", torch.zeros(self.K, dtype=torch.float32))
        self.register_buffer("W", torch.zeros(self.M, self.K, dtype=torch.float32))
        self.register_buffer("C", torch.zeros(self.M, self.K, dtype=torch.float32))

        st = cfg.solver_type.lower()
        if st == "full_woodbury":
            self.register_buffer("R", torch.eye(self.M, dtype=torch.float32) / float(cfg.ridge_lambda))
        elif st == "full_cholesky":
            self.register_buffer("A", torch.zeros(self.M, self.M, dtype=torch.float32))
        elif st == "block_cholesky":
            self.b = min(cfg.block_size, self.M)
            assert self.M % self.b == 0, f"proj_dim ({self.M}) must be divisible by block_size ({self.b})"
            self.num_blocks = self.M // self.b
            self.register_buffer("A_blocks", torch.zeros(self.num_blocks, self.b, self.b, dtype=torch.float32))
        elif st == "lowrank_nystrom":
            self.r = min(cfg.rank, self.M)
            # Low-rank factor B (r x M) such that A ≈ diag(D) + B^T B (Frequent Directions sketch)
            self.register_buffer("B_sketch", torch.zeros(self.r, self.M, dtype=torch.float32))
            self.register_buffer("D_diag", torch.zeros(self.M, dtype=torch.float32))
        else:
            raise ValueError(f"Unknown solver_type: {cfg.solver_type}")

    def _effective_lambda(self, diag_trace_mean: float) -> float:
        lam = float(self.cfg.ridge_lambda)
        if self.cfg.adaptive_damping and self.cfg.state_precision in ("q15", "fp16", "bfp16"):
            # Scale damping gently with feature energy so low-bit condition numbers stay bounded
            lam = max(lam, 1e-3 * max(diag_trace_mean, 1.0))
        return lam

    def _solve_spd_cholesky(self, mat: torch.Tensor, rhs: torch.Tensor, base_lam: float) -> torch.Tensor:
        """Safe Cholesky solver with exponential diagonal jitter fallback if near-singular."""
        eye = torch.eye(mat.shape[-1], device=mat.device, dtype=mat.dtype)
        lam = base_lam
        for _ in range(6):
            reg = mat + lam * eye
            try:
                L = torch.linalg.cholesky(reg)
                return torch.cholesky_solve(rhs, L)
            except RuntimeError:
                lam *= 4.0
        self.diverged = True
        return torch.linalg.pinv(mat + lam * eye) @ rhs

    @torch.no_grad()
    def update_batch(self, z: torch.Tensor, y: torch.Tensor) -> None:
        """Incrementally absorb a batch of projected features `z` (N, M) and labels `y` (N,)."""
        if self.diverged:
            return
        device = self.W.device
        z = self.quant(z.to(device=device, dtype=torch.float32))
        y = y.to(device=device, dtype=torch.long)
        N = z.shape[0]
        self.num_samples_seen += N

        Y = torch.zeros(N, self.K, device=device, dtype=torch.float32)
        Y.scatter_(1, y.unsqueeze(1), 1.0)

        # Update per-class counts for optional GACL-style class-imbalance awareness
        counts = Y.sum(dim=0)
        self.class_counts += counts

        st = self.cfg.solver_type.lower()

        if st == "full_woodbury":
            # Classic sequential/mini-batch Woodbury update (susceptible to low-bit rounding drift!)
            I_n = torch.eye(N, device=device, dtype=torch.float32)
            RZ = self.R @ z.T  # (M, N)
            inner = I_n + z @ RZ  # (N, N)
            try:
                inv_inner = torch.linalg.inv(self.quant(inner))
            except RuntimeError:
                self.diverged = True
                return
            delta_R = self.quant(RZ @ inv_inner @ RZ.T)
            self.R = self.quant(self.R - delta_R)
            err = self.quant(Y - z @ self.W)
            self.W = self.quant(self.W + self.R @ (z.T @ err))
            if not torch.isfinite(self.W).all() or not torch.isfinite(self.R).all() or self.W.abs().max() > 1e5:
                self.diverged = True
            return

        # Accumulate cross-correlation C = sum(z^T Y)
        self.C = self.quant(self.C + z.T @ Y)

        if st == "full_cholesky":
            self.A = self.quant(self.A + z.T @ z)
            lam = self._effective_lambda(float(torch.diagonal(self.A).mean().item()))
            W_new = self._solve_spd_cholesky(self.A, self.C, lam)
            self.W = self.quant(W_new)

        elif st == "block_cholesky":
            # Reshape z into (num_blocks, N, b) and update G independent b x b SPD Gram blocks
            zb = z.view(N, self.num_blocks, self.b).permute(1, 0, 2)  # (G, N, b)
            gram_inc = torch.bmm(zb.transpose(1, 2), zb)              # (G, b, b)
            self.A_blocks = self.quant(self.A_blocks + gram_inc)

            Cb = self.C.view(self.num_blocks, self.b, self.K)
            W_blocks = torch.empty_like(Cb)
            mean_diag = float(self.A_blocks.diagonal(dim1=-2, dim2=-1).mean().item())
            lam = self._effective_lambda(mean_diag)
            for g in range(self.num_blocks):
                W_blocks[g] = self._solve_spd_cholesky(self.A_blocks[g], Cb[g], lam)
            self.W = self.quant(W_blocks.view(self.M, self.K))

        elif st == "lowrank_nystrom":
            # Frequent-Directions streaming low-rank sketch B (r x M) + exact diagonal residual D
            self.D_diag = self.quant(self.D_diag + (z * z).sum(dim=0))
            stacked = torch.cat([self.B_sketch, z], dim=0)  # (r + N, M)
            # SVD on stacked sketch: stacked = U diag(S) Vt
            _, S, Vt = torch.linalg.svd(stacked, full_matrices=False)
            k_keep = min(self.r, S.shape[0])
            s_sq = S[:k_keep] ** 2
            # Shrink squared singular values by delta = s_r^2 (Frequent Directions guarantee)
            delta = (S[self.r] ** 2) if S.shape[0] > self.r else torch.tensor(0.0, device=device)
            s_shrunk = torch.sqrt(torch.clamp(s_sq - delta, min=0.0))
            new_B = torch.zeros_like(self.B_sketch)
            new_B[:k_keep] = s_shrunk.unsqueeze(1) * Vt[:k_keep]
            self.B_sketch = self.quant(new_B)

            # Reconstruct exact diagonal residual: D_res = clamp(D_diag - diag(B^T B), min=0)
            b_diag = (self.B_sketch * self.B_sketch).sum(dim=0)
            d_res = torch.clamp(self.D_diag - b_diag, min=0.0)
            lam = self._effective_lambda(float(self.D_diag.mean().item()))
            inv_d = 1.0 / (d_res + lam)  # (M,)

            # Woodbury solve: (D + B^T B)^{-1} C = D^{-1} C - D^{-1} B^T (I_r + B D^{-1} B^T)^{-1} B D^{-1} C
            inv_d_C = inv_d.unsqueeze(1) * self.C                 # (M, K)
            B_inv_d = self.B_sketch * inv_d.unsqueeze(0)          # (r, M)
            small_mat = B_inv_d @ self.B_sketch.T                 # (r, r)
            rhs_small = self.B_sketch @ inv_d_C                   # (r, K)
            mid = self._solve_spd_cholesky(small_mat, rhs_small, base_lam=1.0)  # + 1.0 * I_r
            W_new = inv_d_C - B_inv_d.T @ mid
            self.W = self.quant(W_new)

        if not torch.isfinite(self.W).all():
            self.diverged = True

    @torch.no_grad()
    def inspect_stability(self) -> StabilityStats:
        """Compute exact condition number and smallest eigenvalue of the regularized system."""
        if self.diverged:
            return StabilityStats(float("inf"), float("nan"), True, self.num_samples_seen)

        st = self.cfg.solver_type.lower()
        if st == "full_woodbury":
            sym_R = 0.5 * (self.R + self.R.T)
            eigs = torch.linalg.eigvalsh(sym_R)
            min_e = float(eigs.min().item())
            max_e = float(eigs.max().item())
            if min_e <= 0.0:
                self.diverged = True
                return StabilityStats(float("inf"), min_e, True, self.num_samples_seen)
            return StabilityStats(max_e / max(min_e, 1e-12), min_e, False, self.num_samples_seen)

        if st == "full_cholesky":
            lam = self._effective_lambda(float(torch.diagonal(self.A).mean().item()))
            reg = 0.5 * (self.A + self.A.T) + lam * torch.eye(self.M, device=self.A.device)
            eigs = torch.linalg.eigvalsh(reg)
            return StabilityStats(float(eigs.max() / eigs.min().clamp(min=1e-12)), float(eigs.min()), False, self.num_samples_seen)

        if st == "block_cholesky":
            mean_diag = float(self.A_blocks.diagonal(dim1=-2, dim2=-1).mean().item())
            lam = self._effective_lambda(mean_diag)
            eye = torch.eye(self.b, device=self.A_blocks.device)
            max_cond = 1.0
            min_eig = float("inf")
            for g in range(self.num_blocks):
                sym = 0.5 * (self.A_blocks[g] + self.A_blocks[g].T) + lam * eye
                eigs = torch.linalg.eigvalsh(sym)
                g_min = float(eigs.min().item())
                g_max = float(eigs.max().item())
                min_eig = min(min_eig, g_min)
                max_cond = max(max_cond, g_max / max(g_min, 1e-12))
            return StabilityStats(max_cond, min_eig, False, self.num_samples_seen)

        # lowrank_nystrom: inspect r x r Woodbury core (I_r + B D^{-1} B^T)
        b_diag = (self.B_sketch * self.B_sketch).sum(dim=0)
        d_res = torch.clamp(self.D_diag - b_diag, min=0.0)
        lam = self._effective_lambda(float(self.D_diag.mean().item()))
        inv_d = 1.0 / (d_res + lam)
        core = torch.eye(self.r, device=self.B_sketch.device) + (self.B_sketch * inv_d.unsqueeze(0)) @ self.B_sketch.T
        eigs = torch.linalg.eigvalsh(0.5 * (core + core.T))
        return StabilityStats(float(eigs.max() / eigs.min().clamp(min=1e-12)), float(eigs.min()), False, self.num_samples_seen)

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_q = self.quant(z.to(device=self.W.device, dtype=torch.float32))
        logits = z_q @ self.W
        if self.cfg.class_balanced_gain and (self.class_counts > 0).any():
            # Mask unseen classes to -inf during class-incremental evaluation
            unseen = self.class_counts <= 0
            logits = logits.masked_fill(unseen.unsqueeze(0), -1e9)
        return logits
