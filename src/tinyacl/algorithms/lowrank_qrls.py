"""Module B: LowRank-QRLS — Decoupled Storage/Compute Analytic CL Head.

Key upgrades incorporating peer-review feedback:
  1. Decouples `storage_precision` (e.g., q15/q7 in SRAM) from `compute_precision` (fp32 on Cortex-M4F/M7 FPU).
  2. Supports separate `gamma_precision` for Gamma (M x C cross-correlation), which dominates SRAM at C=100.
  3. Explicitly distinguishes exact-Gram M=D (`full_cholesky`), exact-order-invariant `block_cholesky`,
     `core_acl` / `lowrank_nystrom` (variance-restored rank-q Woodbury, referencing CORE-ACL arXiv:2611.23040),
     and `full_woodbury` (classic GACL / naive low-bit divergence control).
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
    solver_type: Literal["full_woodbury", "full_cholesky", "block_cholesky", "lowrank_nystrom", "core_acl"] = "block_cholesky"
    state_precision: Literal["fp32", "fp16", "q31", "q15", "q7", "bfp16"] = "q15"
    # Cortex-M4F (FPv4-SP) & M7 (FPv5) have hardware FP32 FPU, NO native FP16 arithmetic!
    compute_precision: Literal["fp32", "q31", "q15"] = "fp32"
    gamma_precision: Optional[Literal["fp32", "fp16", "q31", "q15", "q7", "bfp16"]] = None
    ridge_lambda: float = 1.0
    adaptive_damping: bool = True
    cond_threshold: float = 500.0  # Condition-number-triggered per-block adaptive Tikhonov damping
    block_size: int = 32
    rank: int = 32
    class_balanced_gain: bool = True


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
    """Unified Analytic CL head with decoupled storage & FPU compute precision."""

    def __init__(self, cfg: QRLSConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.M = cfg.feat_dim
        self.K = cfg.num_classes
        self.q_store = FixedPointQuantizer(cfg.state_precision)
        self.q_comp = FixedPointQuantizer(cfg.compute_precision)
        self.q_gamma = FixedPointQuantizer(cfg.gamma_precision or cfg.state_precision)

        self.num_samples_seen = 0
        self.diverged = False

        self.register_buffer("class_counts", torch.zeros(self.K, dtype=torch.float32))
        self.register_buffer("W", torch.zeros(self.M, self.K, dtype=torch.float32))
        self.register_buffer("C", torch.zeros(self.M, self.K, dtype=torch.float32))

        st = self._norm_solver(cfg.solver_type)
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
            self.register_buffer("B_sketch", torch.zeros(self.r, self.M, dtype=torch.float32))
            self.register_buffer("D_diag", torch.zeros(self.M, dtype=torch.float32))
        else:
            raise ValueError(f"Unknown solver_type: {cfg.solver_type}")

    @staticmethod
    def _norm_solver(s: str) -> str:
        s = s.lower()
        return "lowrank_nystrom" if s == "core_acl" else s

    def _effective_lambda(self, diag_trace_mean: float) -> float:
        lam = float(self.cfg.ridge_lambda)
        if self.cfg.adaptive_damping and self.cfg.state_precision in ("q15", "q7", "fp16", "bfp16"):
            lam = max(lam, 1e-3 * max(diag_trace_mean, 1.0))
        return lam

    def _solve_spd_cholesky(self, mat: torch.Tensor, rhs: torch.Tensor, base_lam: float) -> torch.Tensor:
        """Safe Cholesky solver with condition-number-triggered adaptive Tikhonov damping."""
        mat_c = self.q_comp(mat)
        rhs_c = self.q_comp(rhs)
        eye = torch.eye(mat_c.shape[-1], device=mat_c.device, dtype=mat_c.dtype)
        lam = base_lam
        # Condition-number-triggered damping (ablatable stabilization kernel for low-bit storage)
        if self.cfg.adaptive_damping and self.cfg.cond_threshold > 0:
            sym = 0.5 * (mat_c + mat_c.T)
            diag_max = float(torch.diagonal(sym).max().item())
            # Fast Gershgorin / trace upper bound on max eigenvalue: if diag_max / lam > cond_threshold, boost lam
            if diag_max > 0 and (diag_max / max(lam, 1e-8)) > self.cfg.cond_threshold:
                lam = max(lam, diag_max / float(self.cfg.cond_threshold))
        for _ in range(6):
            reg = self.q_comp(mat_c + lam * eye)
            try:
                L = torch.linalg.cholesky(reg)
                return self.q_comp(torch.cholesky_solve(rhs_c, L))
            except RuntimeError:
                lam *= 4.0
        self.diverged = True
        return torch.linalg.pinv(mat_c + lam * eye) @ rhs_c

    @torch.no_grad()
    def update_batch(self, z: torch.Tensor, y: torch.Tensor) -> None:
        """Incrementally absorb a batch of features `z` (N, M) and labels `y` (N,)."""
        if self.diverged:
            return
        device = self.W.device
        z_c = self.q_comp(z.to(device=device, dtype=torch.float32))
        y = y.to(device=device, dtype=torch.long)
        N = z_c.shape[0]
        self.num_samples_seen += N

        Y = torch.zeros(N, self.K, device=device, dtype=torch.float32)
        Y.scatter_(1, y.unsqueeze(1), 1.0)
        self.class_counts += Y.sum(dim=0)

        st = self._norm_solver(self.cfg.solver_type)

        if st == "full_woodbury":
            I_n = torch.eye(N, device=device, dtype=torch.float32)
            R_c = self.q_comp(self.R)
            W_c = self.q_comp(self.W)
            RZ = self.q_comp(R_c @ z_c.T)
            inner = self.q_comp(I_n + z_c @ RZ)
            try:
                inv_inner = self.q_comp(torch.linalg.inv(inner))
            except RuntimeError:
                self.diverged = True
                return
            delta_R = self.q_comp(RZ @ inv_inner @ RZ.T)
            self.R = self.q_store(self.q_comp(R_c - delta_R))
            err = self.q_comp(Y - z_c @ W_c)
            self.W = self.q_store(self.q_comp(W_c + self.q_comp(self.R) @ (z_c.T @ err)))
            if not torch.isfinite(self.W).all() or not torch.isfinite(self.R).all() or self.W.abs().max() > 1e5:
                self.diverged = True
            return

        # Accumulate cross-correlation Gamma = C = sum(z^T Y) in compute_precision, then store in gamma_precision
        C_acc = self.q_comp(self.C + z_c.T @ Y)
        self.C = self.q_gamma(C_acc)

        if st == "full_cholesky":
            A_acc = self.q_comp(self.A + z_c.T @ z_c)
            self.A = self.q_store(A_acc)
            lam = self._effective_lambda(float(torch.diagonal(self.A).mean().item()))
            W_new = self._solve_spd_cholesky(self.A, self.C, lam)
            self.W = self.q_store(W_new)

        elif st == "block_cholesky":
            zb = z_c.view(N, self.num_blocks, self.b).permute(1, 0, 2)  # (G, N, b)
            gram_inc = self.q_comp(torch.bmm(zb.transpose(1, 2), zb))
            self.A_blocks = self.q_store(self.q_comp(self.A_blocks + gram_inc))

            Cb = self.C.view(self.num_blocks, self.b, self.K)
            W_blocks = torch.empty_like(Cb)
            mean_diag = float(self.A_blocks.diagonal(dim1=-2, dim2=-1).mean().item())
            lam = self._effective_lambda(mean_diag)
            for g in range(self.num_blocks):
                W_blocks[g] = self._solve_spd_cholesky(self.A_blocks[g], Cb[g], lam)
            self.W = self.q_store(W_blocks.view(self.M, self.K))

        elif st == "lowrank_nystrom":
            # Variance-restored rank-r Frequent-Directions sketch + Woodbury (CORE-ACL mechanism)
            self.D_diag = self.q_store(self.q_comp(self.D_diag + (z_c * z_c).sum(dim=0)))
            stacked = torch.cat([self.q_comp(self.B_sketch), z_c], dim=0)
            _, S, Vt = torch.linalg.svd(stacked, full_matrices=False)
            k_keep = min(self.r, S.shape[0])
            s_sq = S[:k_keep] ** 2
            delta = (S[self.r] ** 2) if S.shape[0] > self.r else torch.tensor(0.0, device=device)
            s_shrunk = torch.sqrt(torch.clamp(s_sq - delta, min=0.0))
            new_B = torch.zeros_like(self.B_sketch)
            new_B[:k_keep] = s_shrunk.unsqueeze(1) * Vt[:k_keep]
            self.B_sketch = self.q_store(new_B)

            B_c = self.q_comp(self.B_sketch)
            b_diag = (B_c * B_c).sum(dim=0)
            d_res = torch.clamp(self.q_comp(self.D_diag) - b_diag, min=0.0)
            lam = self._effective_lambda(float(self.D_diag.mean().item()))
            inv_d = 1.0 / (d_res + lam)

            inv_d_C = inv_d.unsqueeze(1) * self.q_comp(self.C)
            B_inv_d = B_c * inv_d.unsqueeze(0)
            small_mat = B_inv_d @ B_c.T
            rhs_small = B_c @ inv_d_C
            mid = self._solve_spd_cholesky(small_mat, rhs_small, base_lam=1.0)
            W_new = inv_d_C - B_inv_d.T @ mid
            self.W = self.q_store(W_new)

        if not torch.isfinite(self.W).all():
            self.diverged = True

    @torch.no_grad()
    def inspect_stability(self) -> StabilityStats:
        if self.diverged:
            return StabilityStats(float("inf"), float("nan"), True, self.num_samples_seen)

        st = self._norm_solver(self.cfg.solver_type)
        if st == "full_woodbury":
            sym_R = 0.5 * (self.R + self.R.T)
            eigs = torch.linalg.eigvalsh(sym_R)
            min_e, max_e = float(eigs.min().item()), float(eigs.max().item())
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
            max_cond, min_eig = 1.0, float("inf")
            for g in range(self.num_blocks):
                sym = 0.5 * (self.A_blocks[g] + self.A_blocks[g].T) + lam * eye
                eigs = torch.linalg.eigvalsh(sym)
                g_min, g_max = float(eigs.min().item()), float(eigs.max().item())
                min_eig = min(min_eig, g_min)
                max_cond = max(max_cond, g_max / max(g_min, 1e-12))
            return StabilityStats(max_cond, min_eig, False, self.num_samples_seen)

        b_diag = (self.B_sketch * self.B_sketch).sum(dim=0)
        d_res = torch.clamp(self.D_diag - b_diag, min=0.0)
        lam = self._effective_lambda(float(self.D_diag.mean().item()))
        inv_d = 1.0 / (d_res + lam)
        core = torch.eye(self.r, device=self.B_sketch.device) + (self.B_sketch * inv_d.unsqueeze(0)) @ self.B_sketch.T
        eigs = torch.linalg.eigvalsh(0.5 * (core + core.T))
        return StabilityStats(float(eigs.max() / eigs.min().clamp(min=1e-12)), float(eigs.min()), False, self.num_samples_seen)

    @torch.no_grad()
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        z_c = self.q_comp(z.to(device=self.W.device, dtype=torch.float32))
        logits = z_c @ self.q_comp(self.W)
        if self.cfg.class_balanced_gain and (self.class_counts > 0).any():
            unseen = self.class_counts <= 0
            logits = logits.masked_fill(unseen.unsqueeze(0), -1e9)
        return logits
