"""MCU bare-metal SRAM & Flash budget accountant for TinyACL (<256 KB / <128 KB gate)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


PRECISION_BYTES: Dict[str, float] = {
    "fp32": 4.0,
    "fp16": 2.0,
    "bfp16": 2.0,
    "q31": 4.0,
    "q15": 2.0,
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
        return self.persistent_state_sram_bytes + transient + self.stack_overhead_sram_bytes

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
    rank: int = 32,
    block_size: int = 32,
    packed_symmetric: bool = True,
    arena_reuse: bool = True,
    classifier_in_flash: bool = True,
    stack_kb: float = 8.0,
) -> MCUMemoryBudget:
    """Analytically compute exact MCU SRAM/Flash bytes for any TinyACL configuration."""
    b_state = PRECISION_BYTES[state_precision.lower()]
    backbone_flash = int(backbone_params * (backbone_weight_bits / 8.0)) + 24 * 1024  # +24KB code/meta

    # Projection storage (SeedRP = 4-byte seed; dense Gaussian = d * M * 4 bytes)
    if proj_type in ("rademacher_seed", "hadamard_seed", "none"):
        proj_flash = 16  # seeds + scale metadata
        tile_dim = block_size if solver_type == "block_cholesky" else min(proj_dim, 64)
        proj_scratch = int((feat_dim + tile_dim) * 4)
    else:
        proj_flash = int(feat_dim * proj_dim * 4)
        proj_scratch = int((feat_dim + proj_dim) * 4)

    # Persistent analytic state matrix in SRAM
    if solver_type in ("full_woodbury", "full_cholesky"):
        elems = (proj_dim * (proj_dim + 1) // 2) if (packed_symmetric and solver_type == "full_cholesky") else (proj_dim * proj_dim)
        state_bytes = int(elems * b_state)
        upd_scratch = int((2 * proj_dim + proj_dim) * 4)
    elif solver_type == "block_cholesky":
        n_blocks = max(1, (proj_dim + block_size - 1) // block_size)
        per_block = (block_size * (block_size + 1) // 2) if packed_symmetric else (block_size * block_size)
        state_bytes = int(n_blocks * per_block * b_state)
        # Cholesky scratch for one block b x b in FP32/Q31
        upd_scratch = int((block_size * block_size + 2 * block_size) * 4)
    elif solver_type == "lowrank_nystrom":
        # Low-rank factor U (M x r) + diagonal D (M) + singular values S (r)
        state_bytes = int((proj_dim * rank + proj_dim + rank) * b_state)
        # r x r Woodbury Cholesky workspace + M vector
        upd_scratch = int((rank * rank + 2 * proj_dim + 2 * rank) * 4)
    else:
        raise ValueError(f"Unknown solver_type: {solver_type}")

    # Cross-correlation C (M x K) and linear classifier W (M x K).
    # In BareMetal-ACLR (Module C), W is solved column-by-column into a 1-column SRAM scratch
    # and consolidated to Flash (`classifier_in_flash=True`), avoiding storing both C and W in SRAM.
    cross_corr_bytes = int(proj_dim * num_classes * b_state)
    cls_flash_bytes = int(proj_dim * num_classes * min(b_state, 2.0))
    cls_sram_bytes = int(proj_dim * 4) if classifier_in_flash else cls_flash_bytes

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
        arena_reuse_enabled=arena_reuse,
    )
