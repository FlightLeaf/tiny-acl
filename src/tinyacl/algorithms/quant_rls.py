"""Low-bitwidth & fixed-point RLS simulation operators (Track B).

Implements:
- T0-T4 precision tier parser & store quantizers (FP64/FP32/FP16/BF16, Qx.y, BFP-Q15)
- Rounding (rne/trunc/floor) and overflow (sat/wrap) ablations
- Explicit-asymmetry rank-1 Sherman-Morrison & batched Woodbury updates
- O(b * d^2) algebraically exact two-sided Joseph stabilization
- Information-matrix (C_t, G_t) reference accumulator & exact FP64 Joint Ridge oracle

Shared contract notes (CONTRACT.md §4):
- Never assume R == R.T: explicitly compute both u = R @ h and v = h @ R.
- For batched Woodbury (b >= 2), solve S.T @ K.T = U.T so K = U @ S^{-1} (K @ S == U)
  even when R (and thus S) is asymmetric.
- mode="info_matrix" returns denom_min=float("nan") from step_batch.
- quantize_bfp_q15 uses shared exponent floor(log2(max_abs)) + 1 and safely returns
  zeros when max_abs == 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Literal, Tuple

import torch

RoundingMode = Literal["rne", "trunc", "floor"]
OverflowMode = Literal["sat", "wrap"]
RLSMode = Literal["naive", "joseph", "info_matrix"]

_VALID_ROUNDING = ("rne", "trunc", "floor")
_VALID_OVERFLOW = ("sat", "wrap")

# Base T4 fixed-point formats: (total_bits, frac_bits)
_BASE_QX_Y: dict[str, Tuple[int, int]] = {
    "q7_8": (16, 8),
    "q3_12": (16, 12),
    "q1_14": (16, 14),
    "q0_15": (16, 15),
    "q16_15": (32, 15),
}


@dataclass(frozen=True)
class PrecisionSpec:
    """Parsed precision specification for storage quantization and compute dtype."""

    tier_name: str
    storage_kind: Literal["fp64", "fp32", "fp16", "bf16", "qx_y", "bfp_q15"]
    compute_dtype: torch.dtype
    total_bits: int = 16
    frac_bits: int = 12
    rounding: RoundingMode = "rne"
    overflow: OverflowMode = "sat"


def parse_precision_tier(tier: str) -> PrecisionSpec:
    """Parse canonical precision tier strings into a PrecisionSpec.

    Supported base tiers:
      - T0: 'fp64'
      - T1: 'fp32'
      - T2: 'fp16_fp32acc', 'bf16_fp32acc'
      - T3: 'fp16', 'bf16'
      - T4 static: 'q7_8', 'q3_12', 'q1_14', 'q0_15', 'q16_15' (FP64 compute accumulator)
      - T4 dynamic: 'bfp_q15' (shared power-of-two exponent + Q0.15 mantissa, FP64 acc)
    Optional ablation suffixes on T4 tiers:
      '<base>_{rne|trunc|floor}_{sat|wrap}', e.g. 'q3_12_trunc_sat', 'q3_12_rne_wrap'.
    """
    raw = tier.strip().lower()
    if raw == "fp64":
        return PrecisionSpec(tier_name="fp64", storage_kind="fp64", compute_dtype=torch.float64)
    if raw == "fp32":
        return PrecisionSpec(tier_name="fp32", storage_kind="fp32", compute_dtype=torch.float32)
    if raw == "fp16_fp32acc":
        return PrecisionSpec(tier_name="fp16_fp32acc", storage_kind="fp16", compute_dtype=torch.float32)
    if raw == "bf16_fp32acc":
        return PrecisionSpec(tier_name="bf16_fp32acc", storage_kind="bf16", compute_dtype=torch.float32)
    if raw == "fp16":
        return PrecisionSpec(tier_name="fp16", storage_kind="fp16", compute_dtype=torch.float16)
    if raw == "bf16":
        return PrecisionSpec(tier_name="bf16", storage_kind="bf16", compute_dtype=torch.bfloat16)

    rounding: RoundingMode = "rne"
    overflow: OverflowMode = "sat"
    base = raw

    parts = raw.split("_")
    if len(parts) >= 3 and parts[-2] in _VALID_ROUNDING and parts[-1] in _VALID_OVERFLOW:
        rounding = parts[-2]  # type: ignore[assignment]
        overflow = parts[-1]  # type: ignore[assignment]
        base = "_".join(parts[:-2])

    if base == "bfp_q15":
        return PrecisionSpec(
            tier_name=raw,
            storage_kind="bfp_q15",
            compute_dtype=torch.float64,
            total_bits=16,
            frac_bits=15,
            rounding=rounding,
            overflow=overflow,
        )

    if base in _BASE_QX_Y:
        total_bits, frac_bits = _BASE_QX_Y[base]
        return PrecisionSpec(
            tier_name=raw,
            storage_kind="qx_y",
            compute_dtype=torch.float64,
            total_bits=total_bits,
            frac_bits=frac_bits,
            rounding=rounding,
            overflow=overflow,
        )

    raise ValueError(f"Unsupported precision tier: {tier!r}")


def _round_tensor(x: torch.Tensor, rounding: RoundingMode) -> torch.Tensor:
    if rounding == "rne":
        return torch.round(x)
    if rounding == "trunc":
        return torch.trunc(x)
    if rounding == "floor":
        return torch.floor(x)
    raise ValueError(f"Unsupported rounding mode: {rounding!r}")


@torch.no_grad()
def quantize_qx_y(
    x: torch.Tensor,
    total_bits: int = 16,
    frac_bits: int = 12,
    rounding: RoundingMode = "rne",
    overflow: OverflowMode = "sat",
) -> torch.Tensor:
    """Simulate signed two's-complement fixed-point Q(total-1-frac).frac quantization.

    Non-finite entries (NaN/Inf) are preserved untouched so diagnostics can catch
    divergence rather than silently clamping them to finite bounds.
    """
    if total_bits < 2 or frac_bits < 0 or frac_bits >= total_bits:
        raise ValueError(f"Invalid fixed-point format: total_bits={total_bits}, frac_bits={frac_bits}")
    if rounding not in _VALID_ROUNDING:
        raise ValueError(f"Unsupported rounding mode: {rounding!r}")
    if overflow not in _VALID_OVERFLOW:
        raise ValueError(f"Unsupported overflow mode: {overflow!r}")

    orig_dtype = x.dtype
    xf = x.to(torch.float64)
    finite_mask = torch.isfinite(xf)

    scale = math.ldexp(1.0, frac_bits)  # 2**frac_bits exact in float64
    half = math.ldexp(1.0, total_bits - 1)  # 2**(B-1)
    modulus = math.ldexp(1.0, total_bits)  # 2**B
    qmin = -half
    qmax = half - 1.0

    # Replace non-finite values temporarily to avoid spurious warnings during remainder/clamp
    safe_xf = torch.where(finite_mask, xf, torch.zeros_like(xf))
    q = _round_tensor(safe_xf * scale, rounding)

    if overflow == "sat":
        q = torch.clamp(q, min=qmin, max=qmax)
    else:
        # Exact two's-complement wrap-around modulo 2**total_bits
        q = torch.remainder(q + half, modulus) - half

    out = q / scale
    out = torch.where(finite_mask, out, xf)
    return out.to(orig_dtype)


@torch.no_grad()
def quantize_bfp_q15(
    x: torch.Tensor,
    rounding: RoundingMode = "rne",
    overflow: OverflowMode = "sat",
) -> torch.Tensor:
    """Block floating-point Q15 quantization with matrix-wise power-of-two shared exponent.

    Uses shared exponent e = floor(log2(max_abs)) + 1 so that exact powers of two
    (max_abs == 2^k) scale to 0.5 and do not saturate Q0.15.
    When max_abs == 0, returns an all-zero tensor of the same shape/dtype/device.
    Non-finite tensors are returned cloned unchanged so divergence is preserved.
    """
    orig_dtype = x.dtype
    if x.numel() == 0:
        return x.clone()

    xf = x.to(torch.float64)
    if not bool(torch.isfinite(xf).all().item()):
        return x.clone()

    max_abs = float(xf.abs().max().item())
    if max_abs == 0.0:
        return torch.zeros_like(x)

    exp = math.floor(math.log2(max_abs)) + 1
    scale = math.ldexp(1.0, exp)
    q = quantize_qx_y(
        xf / scale,
        total_bits=16,
        frac_bits=15,
        rounding=rounding,
        overflow=overflow,
    )
    return (q * scale).to(orig_dtype)


def make_store_quant_fn(spec: PrecisionSpec) -> Callable[[torch.Tensor], torch.Tensor]:
    """Build the storage quantization callable for a parsed PrecisionSpec."""
    kind = spec.storage_kind
    if kind == "fp64":
        return lambda t: t.to(torch.float64)
    if kind == "fp32":
        return lambda t: t.to(torch.float32)
    if kind == "fp16":
        # Cast through fp16 storage and back to compute_dtype so T2 simulates FP16 storage + FP32 acc
        cd = spec.compute_dtype
        return lambda t: t.to(torch.float16).to(cd)
    if kind == "bf16":
        cd = spec.compute_dtype
        return lambda t: t.to(torch.bfloat16).to(cd)
    if kind == "qx_y":
        tb, fb, rnd, ovf = spec.total_bits, spec.frac_bits, spec.rounding, spec.overflow
        return lambda t: quantize_qx_y(t, total_bits=tb, frac_bits=fb, rounding=rnd, overflow=ovf)
    if kind == "bfp_q15":
        rnd, ovf = spec.rounding, spec.overflow
        return lambda t: quantize_bfp_q15(t, rounding=rnd, overflow=ovf)
    raise ValueError(f"Unsupported storage_kind: {kind!r}")


@torch.no_grad()
def _solve_woodbury_gain(
    S: torch.Tensor,
    U: torch.Tensor,
    compute_dtype: torch.dtype,
) -> torch.Tensor:
    """Solve S.T @ K.T = U.T => K = U @ S^{-1} (strictly preserves K @ S == U for asymmetric S).

    For fp16/bf16 (no native torch.linalg.solve kernel), promotes to fp32 for the solve
    and casts K immediately back to compute_dtype.
    """
    if compute_dtype in (torch.float16, torch.bfloat16):
        S_solve = S.to(torch.float32)
        U_solve = U.to(torch.float32)
        K_solve = torch.linalg.solve(S_solve.T, U_solve.T).T
        return K_solve.to(compute_dtype)
    return torch.linalg.solve(S.T, U.T).T


def _symmetrize_inplace_like(R: torch.Tensor) -> torch.Tensor:
    return 0.5 * (R + R.T)


@torch.no_grad()
def sm_step_simulated(
    R: torch.Tensor,
    W: torch.Tensor,
    h: torch.Tensor,
    y: torch.Tensor,
    store_quant_fn: Callable[[torch.Tensor], torch.Tensor],
    compute_dtype: torch.dtype = torch.float32,
    symmetrize: bool = False,
    mode: Literal["naive", "joseph"] = "naive",
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Rank-1 Sherman-Morrison or O(d^2) two-sided Joseph update.

    Explicitly computes BOTH u = R_c @ h_c and v = h_c @ R_c (never assumes R == R.T).
    Returns (store_quant_fn(R_new), store_quant_fn(W_new), denom_val).
    """
    if mode not in ("naive", "joseph"):
        raise ValueError(f"sm_step_simulated supports mode in {{'naive', 'joseph'}}, got {mode!r}")

    R_c = R.to(compute_dtype)
    W_c = W.to(compute_dtype)
    h_c = h.to(compute_dtype)
    y_c = y.to(compute_dtype)

    u = R_c @ h_c  # [d]
    v = h_c @ R_c  # [d]  (differs from u whenever R_c is asymmetric!)

    # Compute denominator strictly in compute_dtype for simulation fidelity
    denom_t = torch.ones((), dtype=compute_dtype, device=R_c.device) + torch.dot(h_c, u)
    denom_val = float(denom_t.to(torch.float64).item())

    if not math.isfinite(denom_val) or denom_val == 0.0:
        nan_R = torch.full_like(R_c, float("nan"))
        nan_W = torch.full_like(W_c, float("nan"))
        return nan_R, nan_W, denom_val

    k = u / denom_t  # [d]

    if mode == "naive":
        R_new = R_c - torch.outer(k, v)
    else:
        # O(d^2) algebraically exact two-sided Joseph form: (I - k h^T) R (I - h k^T) + k k^T
        T1 = R_c - torch.outer(k, v)
        T2 = T1 - torch.outer(T1 @ h_c, k)
        R_new = T2 + torch.outer(k, k)

    if symmetrize:
        R_new = _symmetrize_inplace_like(R_new)

    err = y_c - h_c @ W_c  # [C]
    W_new = W_c + torch.outer(k, err)

    return store_quant_fn(R_new), store_quant_fn(W_new), denom_val


@torch.no_grad()
def woodbury_step_simulated(
    R: torch.Tensor,
    W: torch.Tensor,
    H: torch.Tensor,
    Y: torch.Tensor,
    store_quant_fn: Callable[[torch.Tensor], torch.Tensor],
    compute_dtype: torch.dtype = torch.float32,
    symmetrize: bool = False,
    mode: Literal["naive", "joseph"] = "naive",
) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
    """Batched Woodbury (b >= 1) update with FP64 S-matrix conditioning diagnostics.

    - For b == 1: delegates directly to sm_step_simulated, returning woodbury_cond2 = 1.0.
    - For b >= 2: solves S.T @ K.T = U.T so K = U @ S^{-1} (strictly K @ S == U under
      asymmetric R). Returns (R_q, W_q, denom_min, woodbury_cond2).
    """
    if mode not in ("naive", "joseph"):
        raise ValueError(f"woodbury_step_simulated supports mode in {{'naive', 'joseph'}}, got {mode!r}")

    if H.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"Expected 2D tensors H [b, d] and Y [b, C], got {H.shape} and {Y.shape}")
    b = H.shape[0]
    if b == 1:
        R_q, W_q, denom_val = sm_step_simulated(
            R, W, H[0], Y[0],
            store_quant_fn=store_quant_fn,
            compute_dtype=compute_dtype,
            symmetrize=symmetrize,
            mode=mode,
        )
        return R_q, W_q, denom_val, 1.0

    R_c = R.to(compute_dtype)
    W_c = W.to(compute_dtype)
    H_c = H.to(compute_dtype)
    Y_c = Y.to(compute_dtype)

    U = R_c @ H_c.T  # [d, b]
    V = H_c @ R_c    # [b, d]
    I_b = torch.eye(b, dtype=compute_dtype, device=R_c.device)
    S = I_b + H_c @ U  # [b, b]

    # FP64 diagnostics on S
    S_fp64 = S.to(torch.float64)
    if not bool(torch.isfinite(S_fp64).all().item()):
        nan_R = torch.full_like(R_c, float("nan"))
        nan_W = torch.full_like(W_c, float("nan"))
        return nan_R, nan_W, float("nan"), float("inf")

    S_sym = 0.5 * (S_fp64 + S_fp64.T)
    eig_s = torch.linalg.eigvalsh(S_sym)
    denom_min = float(eig_s.min().item())
    s_sv = torch.linalg.svdvals(S_fp64)
    s_min = float(s_sv.min().item())
    s_max = float(s_sv.max().item())
    woodbury_cond2 = (s_max / s_min) if s_min > 0.0 else float("inf")

    try:
        K = _solve_woodbury_gain(S, U, compute_dtype=compute_dtype)  # [d, b]
    except RuntimeError:
        nan_R = torch.full_like(R_c, float("nan"))
        nan_W = torch.full_like(W_c, float("nan"))
        return nan_R, nan_W, denom_min, woodbury_cond2

    if not bool(torch.isfinite(K).all().item()):
        nan_R = torch.full_like(R_c, float("nan"))
        nan_W = torch.full_like(W_c, float("nan"))
        return nan_R, nan_W, denom_min, woodbury_cond2

    if mode == "naive":
        R_new = R_c - K @ V
    else:
        # O(b * d^2) algebraically exact two-sided Joseph form: (I - K H) R (I - H^T K^T) + K K^T
        T1 = R_c - K @ V
        T2 = T1 - (T1 @ H_c.T) @ K.T
        R_new = T2 + K @ K.T

    if symmetrize:
        R_new = _symmetrize_inplace_like(R_new)

    err = Y_c - H_c @ W_c  # [b, C]
    W_new = W_c + K @ err

    return store_quant_fn(R_new), store_quant_fn(W_new), denom_min, woodbury_cond2


class StreamingRLSEngine:
    """Unified streaming RLS state machine for mode in {'naive', 'joseph', 'info_matrix'}.

    At step 0:
      - 'naive'/'joseph': R = store_quant_fn((1/gamma) * I_d), W = store_quant_fn(zeros(d, C))
        (exposes static fixed-point initialization saturation/wrap faithfully).
      - 'info_matrix': C = store_quant_fn(gamma * I_d), G = store_quant_fn(zeros(d, C)).
    """

    def __init__(
        self,
        d: int,
        num_classes: int,
        gamma: float,
        precision_spec: PrecisionSpec,
        mode: RLSMode = "naive",
        symmetrize: bool = False,
        device: torch.device | str = "cpu",
    ) -> None:
        if mode not in ("naive", "joseph", "info_matrix"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if gamma <= 0.0:
            raise ValueError(f"gamma must be positive, got {gamma}")

        self.d = int(d)
        self.num_classes = int(num_classes)
        self.gamma = float(gamma)
        self.spec = precision_spec
        self.mode: RLSMode = mode
        self.symmetrize = bool(symmetrize)
        self.device = torch.device(device)
        self.compute_dtype = precision_spec.compute_dtype
        self.store_quant_fn = make_store_quant_fn(precision_spec)

        if self.mode in ("naive", "joseph"):
            R0 = (1.0 / self.gamma) * torch.eye(self.d, dtype=self.compute_dtype, device=self.device)
            W0 = torch.zeros(self.d, self.num_classes, dtype=self.compute_dtype, device=self.device)
            self.R = self.store_quant_fn(R0)
            self.W = self.store_quant_fn(W0)
            self.C: torch.Tensor | None = None
            self.G: torch.Tensor | None = None
        else:
            C0 = self.gamma * torch.eye(self.d, dtype=self.compute_dtype, device=self.device)
            G0 = torch.zeros(self.d, self.num_classes, dtype=self.compute_dtype, device=self.device)
            self.C = self.store_quant_fn(C0)
            self.G = self.store_quant_fn(G0)
            self.R = None  # type: ignore[assignment]
            self.W = None  # type: ignore[assignment]

    @torch.no_grad()
    def step_batch(self, H_b: torch.Tensor, Y_b: torch.Tensor) -> Tuple[float, float]:
        """Advance state on batch H_b [b, d], Y_b [b, C]. Returns (denom_min, woodbury_cond2).

        For mode='info_matrix', denom_min is always float('nan') because no Sherman-Morrison
        or Woodbury denominator is formed.
        """
        if self.mode in ("naive", "joseph"):
            self.R, self.W, denom_min, woodbury_cond2 = woodbury_step_simulated(
                self.R,
                self.W,
                H_b,
                Y_b,
                store_quant_fn=self.store_quant_fn,
                compute_dtype=self.compute_dtype,
                symmetrize=self.symmetrize,
                mode=self.mode,
            )
            return denom_min, woodbury_cond2

        assert self.C is not None and self.G is not None
        H_c = H_b.to(device=self.device, dtype=self.compute_dtype)
        Y_c = Y_b.to(device=self.device, dtype=self.compute_dtype)
        C_new = self.C.to(self.compute_dtype) + H_c.T @ H_c
        if self.symmetrize:
            C_new = _symmetrize_inplace_like(C_new)
        G_new = self.G.to(self.compute_dtype) + H_c.T @ Y_c
        self.C = self.store_quant_fn(C_new)
        self.G = self.store_quant_fn(G_new)
        return float("nan"), 1.0

    @torch.no_grad()
    def snapshot_R_W(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (R_eff, W_eff) on an identical metric basis across all 3 modes."""
        if self.mode in ("naive", "joseph"):
            return self.R, self.W

        assert self.C is not None and self.G is not None
        C_c = self.C.to(self.compute_dtype)
        G_c = self.G.to(self.compute_dtype)
        if not bool(torch.isfinite(C_c).all().item()) or not bool(torch.isfinite(G_c).all().item()):
            nan_R = torch.full((self.d, self.d), float("nan"), dtype=self.compute_dtype, device=self.device)
            nan_W = torch.full((self.d, self.num_classes), float("nan"), dtype=self.compute_dtype, device=self.device)
            return nan_R, nan_W

        I_d = torch.eye(self.d, dtype=self.compute_dtype, device=self.device)
        try:
            if self.compute_dtype in (torch.float16, torch.bfloat16):
                C_s = C_c.to(torch.float32)
                G_s = G_c.to(torch.float32)
                I_s = I_d.to(torch.float32)
                W_eff = torch.linalg.solve(C_s, G_s).to(self.compute_dtype)
                R_eff = torch.linalg.solve(C_s, I_s).to(self.compute_dtype)
            else:
                W_eff = torch.linalg.solve(C_c, G_c)
                R_eff = torch.linalg.solve(C_c, I_d)
        except RuntimeError:
            nan_R = torch.full((self.d, self.d), float("nan"), dtype=self.compute_dtype, device=self.device)
            nan_W = torch.full((self.d, self.num_classes), float("nan"), dtype=self.compute_dtype, device=self.device)
            return nan_R, nan_W

        return R_eff, W_eff


@torch.no_grad()
def solve_joint_ridge_fp64(
    H: torch.Tensor,
    Y: torch.Tensor,
    gamma: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 Joint Ridge oracle: C = gamma * I + H^T H, R = C^{-1}, W = C^{-1} H^T Y."""
    if gamma <= 0.0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    H64 = H.to(torch.float64)
    Y64 = Y.to(torch.float64)
    d = H64.shape[1]
    I_d = torch.eye(d, dtype=torch.float64, device=H64.device)
    C = gamma * I_d + H64.T @ H64
    G = H64.T @ Y64
    R_oracle = torch.linalg.solve(C, I_d)
    W_oracle = torch.linalg.solve(C, G)
    return R_oracle, W_oracle
