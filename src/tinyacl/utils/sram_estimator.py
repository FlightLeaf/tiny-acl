"""MCU bare-metal SRAM & Flash budget accountant (sub-256 KB SRAM gate).

Unified symmetric peak SRAM model across ALL methods (TinyACL and baselines):
    Peak SRAM = Persistent_State + max(Forward_Arena, Solver_Workspace) + Stack(8 KB) + HAL(5 KB)

Supports decoupled `state_precision` (covariance/sketch), `gamma_precision` (M x C),
`o_fscil_prototype` (Wibowo et al., DATE 2024), and `M = D` direct exact Chan/Welford Cholesky.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple


DEFAULT_STACK_KB: float = 8.0
DEFAULT_HAL_KB: float = 5.0  # Measured STM32H7A3 HAL/BSP/startup static overhead = 5,120 B (5.00 KB)

PRECISION_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bfp16": 2.0,
    "q31": 4.0,
    "q15": 2.0,
    "q12": 1.5,
    "q10": 1.25,
    "q7": 1.0,
    "q7_global": 1.0,
    "int8": 1.0,
    "int4": 0.5,
}


@dataclass
class MCUMemoryBudget:
    """Detailed bare-metal SRAM and Flash footprint breakdown in bytes."""

    backbone_flash_bytes: int
    projection_flash_bytes: int
    classifier_flash_bytes: int
    forward_arena_sram_bytes: int
    projection_scratch_sram_bytes: int
    state_matrix_sram_bytes: int
    cross_corr_sram_bytes: int
    classifier_sram_bytes: int
    update_scratch_sram_bytes: int
    stack_overhead_sram_bytes: int
    hal_overhead_sram_bytes: int = int(DEFAULT_HAL_KB * 1024)
    arena_reuse_enabled: bool = True

    @property
    def total_flash_bytes(self) -> int:
        return self.backbone_flash_bytes + self.projection_flash_bytes + self.classifier_flash_bytes

    @property
    def persistent_state_sram_bytes(self) -> int:
        return self.state_matrix_sram_bytes + self.cross_corr_sram_bytes + self.classifier_sram_bytes

    @property
    def peak_sram_bytes(self) -> int:
        transient_update = self.projection_scratch_sram_bytes + self.update_scratch_sram_bytes
        if self.arena_reuse_enabled:
            transient = max(self.forward_arena_sram_bytes, transient_update)
        else:
            transient = self.forward_arena_sram_bytes + transient_update
        return (
            self.persistent_state_sram_bytes
            + transient
            + self.stack_overhead_sram_bytes
            + self.hal_overhead_sram_bytes
        )

    @property
    def peak_sram_kb(self) -> float:
        return self.peak_sram_bytes / 1024.0

    @property
    def total_flash_kb(self) -> float:
        return self.total_flash_bytes / 1024.0

    def fits_budget(self, sram_limit_kb: float = 256.0, flash_limit_kb: float = 1024.0) -> bool:
        return self.peak_sram_kb <= sram_limit_kb and self.total_flash_kb <= flash_limit_kb

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_flash_kb": round(self.total_flash_kb, 2),
            "backbone_flash_kb": round(self.backbone_flash_bytes / 1024.0, 2),
            "projection_flash_kb": round(self.projection_flash_bytes / 1024.0, 2),
            "peak_sram_kb": round(self.peak_sram_kb, 2),
            "persistent_state_sram_kb": round(self.persistent_state_sram_bytes / 1024.0, 2),
            "state_matrix_sram_kb": round(self.state_matrix_sram_bytes / 1024.0, 2),
            "cross_corr_sram_kb": round(self.cross_corr_sram_bytes / 1024.0, 2),
            "classifier_sram_kb": round(self.classifier_sram_bytes / 1024.0, 2),
            "forward_arena_sram_kb": round(self.forward_arena_sram_bytes / 1024.0, 2),
            "update_scratch_sram_kb": round(
                (self.projection_scratch_sram_bytes + self.update_scratch_sram_bytes) / 1024.0, 2
            ),
            "arena_reuse_enabled": self.arena_reuse_enabled,
            "fits_256kb_sram": self.fits_budget(256.0),
            "fits_128kb_sram": self.fits_budget(128.0),
        }


def estimate_tinyacl_memory(
    backbone_params: int,
    backbone_weight_bits: int,
    forward_arena_kb: float,
    feat_dim: int,
    proj_dim: int,
    num_classes: int,
    proj_type: str,
    solver_type: str,
    state_precision: str = "q15",
    gamma_precision: Optional[str] = None,
    rank: int = 32,
    block_size: int = 32,
    packed_symmetric: bool = True,
    arena_reuse: bool = True,
    classifier_in_flash: bool = True,
    stack_kb: float = DEFAULT_STACK_KB,
    hal_kb: float = DEFAULT_HAL_KB,
) -> MCUMemoryBudget:
    """Analytically compute exact MCU SRAM/Flash bytes for any TinyACL / O-FSCIL configuration."""
    b_state = PRECISION_BYTES[state_precision.lower()]
    b_gamma = PRECISION_BYTES[(gamma_precision or state_precision).lower()]
    backbone_flash = int(backbone_params * (backbone_weight_bits / 8.0)) + 24 * 1024

    eff_dim = feat_dim if proj_type == "none" else proj_dim
    st = solver_type.lower()
    if st == "core_acl":
        st = "lowrank_nystrom"

    if proj_type == "none":
        proj_flash = 0
        proj_scratch = 0
    elif proj_type in ("rademacher_seed", "topk_sparse_seed", "hadamard_seed"):
        proj_flash = 16
        tile_dim = block_size if st == "block_cholesky" else min(eff_dim, 64)
        proj_scratch = int((feat_dim + tile_dim) * 4)
    else:
        proj_flash = int(feat_dim * eff_dim * 4)
        proj_scratch = int((feat_dim + eff_dim) * 4)

    if st == "o_fscil_prototype":
        # Expandable quantized class prototype matrix (D x C) + per-class counters (4*C)
        state_bytes = int(num_classes * 4)
        cross_corr_bytes = int(eff_dim * num_classes * b_gamma)
        cls_flash_bytes = cross_corr_bytes
        cls_sram_bytes = 0
        upd_scratch = int(eff_dim * 4)
    else:
        if st in ("full_woodbury", "full_cholesky"):
            elems = (eff_dim * (eff_dim + 1) // 2) if (packed_symmetric and st == "full_cholesky") else (eff_dim * eff_dim)
            state_bytes = int(elems * b_state)
            # Exact FP32 packed lower-triangular Cholesky workspace L_packed + 3 scratch vectors
            upd_scratch = int((elems + 3 * eff_dim) * 4) if st == "full_cholesky" else int((3 * eff_dim) * 4)
        elif st == "block_cholesky":
            n_blocks = max(1, (eff_dim + block_size - 1) // block_size)
            per_block = (block_size * (block_size + 1) // 2) if packed_symmetric else (block_size * block_size)
            state_bytes = int(n_blocks * per_block * b_state)
            upd_scratch = int((block_size * block_size + 2 * block_size) * 4)
        elif st == "lowrank_nystrom":
            state_bytes = int((eff_dim * rank + eff_dim + rank) * b_state)
            upd_scratch = int((rank * rank + 2 * eff_dim + 2 * rank) * 4)
        else:
            raise ValueError(f"Unknown solver_type: {solver_type}")

        cross_corr_bytes = int(eff_dim * num_classes * b_gamma)
        cls_flash_bytes = int(eff_dim * num_classes * min(b_gamma, 2.0))
        cls_sram_bytes = int(eff_dim * 4) if classifier_in_flash else cls_flash_bytes

    return MCUMemoryBudget(
        backbone_flash_bytes=backbone_flash,
        projection_flash_bytes=proj_flash,
        classifier_flash_bytes=cls_flash_bytes,
        forward_arena_sram_bytes=int(forward_arena_kb * 1024),
        projection_scratch_sram_bytes=proj_scratch,
        state_matrix_sram_bytes=state_bytes,
        cross_corr_sram_bytes=cross_corr_bytes,
        classifier_sram_bytes=cls_sram_bytes,
        update_scratch_sram_bytes=upd_scratch,
        stack_overhead_sram_bytes=int(stack_kb * 1024),
        hal_overhead_sram_bytes=int(hal_kb * 1024),
        arena_reuse_enabled=arena_reuse,
    )


def estimate_welford_tinyacl_sram(
    feat_dim: int,
    num_classes: int,
    forward_arena_kb: float,
    state_prec: str = "q15",
    gamma_prec: str = "q7",
    stack_kb: float = DEFAULT_STACK_KB,
    hal_kb: float = DEFAULT_HAL_KB,
) -> Tuple[float, float, float]:
    """Exact C99-aligned SRAM breakdown for TinyACL v3.0 (Chan/Welford PSD + QA-OAS-Cum + Packed FP32 Cholesky).

    Matches `sizeof(tinyacl_state_t)` and `sizeof(tinyacl_workspace_t)` in `tinyacl_v3.h`
    to the exact byte (including 20 B scalar header with `+4 B sum_delta2` and 4-byte struct padding):
      - D=179, K=100, Q15/Q7  -> state = 51,340 B (50.14 KB), workspace = 66,588 B (65.03 KB)
      - D=192, K=100, Q15/Q7  -> state = 57,476 B (56.13 KB), workspace = 76,416 B (74.62 KB)
      - D=192, K=100, Q15/Q15 -> state = 76,676 B (74.88 KB), workspace = 76,416 B (74.62 KB)
      - D=192, K=100, Q7/Q7   -> state = 38,948 B (38.04 KB), workspace = 76,416 B (74.62 KB)

    Returns:
        (state_kb, workspace_kb, peak_sram_kb) under the unified formula:
        peak_sram = state + max(forward_arena, workspace) + stack (8 KB) + HAL (5 KB).
    """
    sb = PRECISION_BYTES[state_prec.lower()]
    gb = PRECISION_BYTES[gamma_prec.lower()]
    tri = (feat_dim * (feat_dim + 1)) // 2

    # 20 B header (feat_dim, num_classes, n_total, c_q, scale_S, sum_delta2) + packed S + C
    raw_prefix = 20 + int(round(tri * sb)) + int(round(feat_dim * num_classes * gb))
    # 4-byte alignment padding before float scale_C[K]
    aligned_prefix = ((raw_prefix + 3) // 4) * 4
    state_bytes = aligned_prefix + num_classes * 12  # scale_C (4K) + counts (4K) + bias (4K)

    # Exact sizeof(tinyacl_workspace_t): float L_packed[tri] + 3 * float[D]
    ws_bytes = (tri + 3 * feat_dim) * 4

    arena_bytes = int(round(forward_arena_kb * 1024.0))
    overhead_bytes = int(round((stack_kb + hal_kb) * 1024.0))
    peak_bytes = state_bytes + max(arena_bytes, ws_bytes) + overhead_bytes
    return (
        round(state_bytes / 1024.0, 2),
        round(ws_bytes / 1024.0, 2),
        round(peak_bytes / 1024.0, 2),
    )


def estimate_dense_baseline_sram(
    feat_dim: int,
    num_classes: int,
    forward_arena_kb: float,
    cov_prec: str = "fp32",
    proto_prec: str = "fp32",
    num_cov_matrices: int = 1,
    per_class_cov: bool = False,
    stack_kb: float = DEFAULT_STACK_KB,
    hal_kb: float = DEFAULT_HAL_KB,
) -> Tuple[float, float]:
    """Exact SRAM estimate matching actual dense-matrix baseline implementations in `baselines.py`.

    Assumes linear head `W` is streamed to Flash XIP (same deployment assumption as TinyACL)
    while retaining the baseline's actual persistent covariance tensor layout:
      - DeepSLDA (Dense FP32): 1 full D*D FP32 `sigma` + K*D FP32 `mu_k` + counts/bias.
      - DeepSLDA (Dense Q15/Q7): 1 full D*D Q15 `sigma` + K*D Q7 `mu_k` + scales/counts/bias.
      - FeCAM-Shared (Original Dense+Prec FP32): 2 full D*D FP32 (`shared_S` + `shared_prec`) + `mu_k`.
      - FeCAM-Shared (Quantized Cholesky-XIP Q15/Q7): 1 full D*D Q15 `shared_S` + K*D Q7 `mu_k` (no resident `shared_prec`).
      - FeCAM-PerClass (Original Dense+Prec FP32): 2*K full D*D FP32 (`cls_S` + `cls_prec`) + `mu_k`.
    """
    cb = PRECISION_BYTES[cov_prec.lower()]
    pb = PRECISION_BYTES[proto_prec.lower()]
    cov_count = (num_cov_matrices * num_classes) if per_class_cov else num_cov_matrices
    cov_bytes = int(round(cov_count * feat_dim * feat_dim * cb))
    proto_bytes = int(round(num_classes * feat_dim * pb))
    meta_bytes = num_classes * (12 if proto_prec.lower() != "fp32" else 8)
    state_bytes = cov_bytes + proto_bytes + meta_bytes

    tri = (feat_dim * (feat_dim + 1)) // 2
    ws_bytes = (tri + 3 * feat_dim) * 4
    arena_bytes = int(round(forward_arena_kb * 1024.0))
    overhead_bytes = int(round((stack_kb + hal_kb) * 1024.0))
    peak_bytes = state_bytes + max(arena_bytes, ws_bytes) + overhead_bytes
    return round(state_bytes / 1024.0, 2), round(peak_bytes / 1024.0, 2)


def unified_method_sram_kb(
    method: str,
    feat_dim: int,
    num_classes: int,
    forward_arena_kb: float,
    backbone_params: int = 81648,
    stack_kb: float = DEFAULT_STACK_KB,
    hal_kb: float = DEFAULT_HAL_KB,
    baseline_mode: str = "impl",
) -> Tuple[Optional[float], Optional[float]]:
    """Canonical unified (state_kb, peak_sram_kb) lookup for every benchmarked method.

    Args:
        baseline_mode:
            - "impl" (default, Round 2 CRITICAL-2 fix): reflects actual data structures in
              `src/tinyacl/algorithms/baselines.py` (dense D*D matrices; FeCAM FP32 keeps
              resident inverse; W assumed Flash-XIP uniformly across methods).
            - "packed_lb": theoretical lower bound assuming baselines are manually re-engineered
              with TinyACL's packed lower-triangle storage and no resident inverse.
    """
    overhead_kb = stack_kb + hal_kb
    if method == "LifeLearner_Lite_64KB":
        return 64.0, round(64.0 + forward_arena_kb + overhead_kb, 2)
    if method in ("Light_EWC", "Light_LwF", "Finetune_LowerBound"):
        # Head-only SGD/regularized head: W + b (+ Fisher diag for EWC / old logits buffer for LwF)
        head_kb = round((num_classes * (feat_dim + 1) * 4) / 1024.0, 2)
        extra_kb = head_kb if method == "Light_EWC" else 0.0
        st_kb = round(head_kb + extra_kb, 2)
        return st_kb, round(st_kb + forward_arena_kb + overhead_kb, 2)
    if method == "TTE_SparseCL_25pct":
        # Sparse top-25% head + gradient buffer
        st_kb = round((num_classes * (feat_dim + 1) * 4 * 1.25) / 1024.0, 2)
        return st_kb, round(st_kb + forward_arena_kb + overhead_kb, 2)
    if method == "O-FSCIL_Proto_INT8":
        mem = estimate_tinyacl_memory(
            backbone_params, 8, forward_arena_kb, feat_dim, feat_dim, num_classes,
            "none", "o_fscil_prototype", "q7", gamma_precision="q7",
            stack_kb=stack_kb, hal_kb=hal_kb,
        )
        return round(mem.persistent_state_sram_bytes / 1024.0, 2), round(mem.peak_sram_kb, 2)
    if method == "SeedRP512_CORE-ACL_r32":
        mem = estimate_tinyacl_memory(
            backbone_params, 8, forward_arena_kb, feat_dim, 512, num_classes,
            "rademacher_seed", "core_acl", "q15", gamma_precision="q7", rank=32,
            stack_kb=stack_kb, hal_kb=hal_kb,
        )
        return round(mem.persistent_state_sram_bytes / 1024.0, 2), round(mem.peak_sram_kb, 2)
    if method in ("Raw_Ridge_M=D_Q15", "Raw_Ridge_Clean_Q15"):
        mem = estimate_tinyacl_memory(
            backbone_params, 8, forward_arena_kb, feat_dim, feat_dim, num_classes,
            "none", "full_cholesky", "q15", gamma_precision="q7",
            stack_kb=stack_kb, hal_kb=hal_kb,
        )
        return round(mem.persistent_state_sram_bytes / 1024.0, 2), round(mem.peak_sram_kb, 2)
    if method in ("TinyACL_v3_QA-OAS_Q15Q7", "TinyACL_v3_QA-Cond_Q15Q7"):
        st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q7", stack_kb, hal_kb)
        return st, pk
    if method in ("TinyACL_v3_QA-OAS_Q15Q15", "TinyACL_v3_QA-Cond_Q15Q15"):
        st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q15", stack_kb, hal_kb)
        return st, pk
    if method in ("TinyACL_v3_QA-OAS_Q7Q7", "TinyACL_v3_QA-Cond_Q7Q7"):
        st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q7", "q7", stack_kb, hal_kb)
        return st, pk
    if method in ("TinyACL_v3_FP32_Upper", "TinyACL_v3_FP32_Ref"):
        st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "fp32", "fp32", stack_kb, hal_kb)
        return st, pk

    # --- Deep SLDA & FeCAM: exact impl vs packed lower-bound ---
    if method in ("DeepSLDA_Plastic_FP32", "DeepSLDA_Fixed_FP32"):
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "fp32", "fp32", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "fp32", "fp32", 1, False, stack_kb, hal_kb)
    if method == "DeepSLDA_Plastic_Q15Q7":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q7", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q7", 1, False, stack_kb, hal_kb)
    if method == "DeepSLDA_Plastic_Q15Q15":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q15", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q15", 1, False, stack_kb, hal_kb)
    if method == "DeepSLDA_Plastic_Q7Q7":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q7", "q7", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "q7", "q7", 1, False, stack_kb, hal_kb)
    if method == "FeCAM_Shared_FP32":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "fp32", "fp32", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "fp32", "fp32", 2, False, stack_kb, hal_kb)
    if method == "FeCAM_Shared_Q15Q7":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q7", stack_kb, hal_kb)
            return st, pk
        # Quantized FeCAM solves W via Cholesky during consolidation (no resident inverse matrix!)
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q7", 1, False, stack_kb, hal_kb)
    if method == "FeCAM_Shared_Q15Q15":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q15", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "q15", "q15", 1, False, stack_kb, hal_kb)
    if method == "FeCAM_Shared_Q7Q7":
        if baseline_mode == "packed_lb":
            st, _, pk = estimate_welford_tinyacl_sram(feat_dim, num_classes, forward_arena_kb, "q7", "q7", stack_kb, hal_kb)
            return st, pk
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "q7", "q7", 1, False, stack_kb, hal_kb)
    if method == "FeCAM_PerClass_OOM":
        if baseline_mode == "packed_lb":
            tri = (feat_dim * (feat_dim + 1)) // 2
            st_kb = round((num_classes * (tri + feat_dim) * 4) / 1024.0, 1)
            ws_kb = round(((tri + 3 * feat_dim) * 4) / 1024.0, 2)
            return st_kb, round(st_kb + max(forward_arena_kb, ws_kb) + overhead_kb, 1)
        return estimate_dense_baseline_sram(feat_dim, num_classes, forward_arena_kb, "fp32", "fp32", 2, True, stack_kb, hal_kb)
    return None, None
