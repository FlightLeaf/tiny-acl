"""Autocorrelated continual learning stream builders for destructive stress testing.

Implements the strict permutation contract from CONTRACT.md §3:
  - Core builders (`iid`, `markov_burst`, `dirichlet_temporal`, `feature_walk`) return
    `order: np.ndarray [N]` with `dtype=np.int64`, guaranteed to be a duplicate-free
    complete permutation of `0..N-1`.
  - Optional feature-space overlays (`apply_static_frame_jitter`, `apply_feature_domain_drift`)
    remain strictly separated from the permutation contract and default to no-op.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, Literal, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

StreamType = Literal["iid", "markov_burst", "dirichlet_temporal", "feature_walk"]


def _as_1d_int64_targets(targets: np.ndarray | torch.Tensor) -> np.ndarray:
    if isinstance(targets, torch.Tensor):
        arr = targets.detach().cpu().numpy()
    else:
        arr = np.asarray(targets)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D targets array, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("targets must be non-empty")
    return arr.astype(np.int64, copy=False)


def validate_permutation(order: np.ndarray, n_expected: int) -> None:
    """Assert `order` is a duplicate-free int64 complete permutation of `0..n_expected-1`."""
    if not isinstance(order, np.ndarray):
        raise ValueError(f"Expected np.ndarray, got {type(order).__name__}")
    if order.ndim != 1 or order.shape[0] != n_expected:
        raise ValueError(f"Expected 1D array of length {n_expected}, got shape {order.shape}")
    if order.dtype != np.int64:
        raise ValueError(f"Expected dtype int64, got {order.dtype}")
    if n_expected == 0:
        return
    if not np.array_equal(np.sort(order), np.arange(n_expected, dtype=np.int64)):
        raise ValueError("order is not a duplicate-free complete permutation of 0..N-1")


def build_iid_stream(targets: np.ndarray, seed: int = 42) -> np.ndarray:
    """Baseline uniform IID permutation of 0..N-1."""
    t = _as_1d_int64_targets(targets)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(t)).astype(np.int64)
    validate_permutation(order, len(t))
    return order


def build_markov_burst_stream(
    targets: np.ndarray,
    p_stay: float = 0.95,
    seed: int = 42,
) -> np.ndarray:
    """Axis A: Markov sticky-class burst stream without replacement.

    Expected burst length is approximately `1 / (1 - p_stay)`.
    """
    if not (0.0 <= float(p_stay) <= 1.0):
        raise ValueError(f"p_stay must be in [0.0, 1.0], got {p_stay}")
    t = _as_1d_int64_targets(targets)
    rng = np.random.default_rng(seed)
    classes = np.unique(t)
    pools: Dict[int, deque[int]] = {}
    for c in classes:
        idx = np.where(t == c)[0]
        rng.shuffle(idx)
        pools[int(c)] = deque(idx.tolist())

    n = len(t)
    order = np.empty(n, dtype=np.int64)
    curr_c = int(rng.choice(classes))
    for i in range(n):
        if len(pools[curr_c]) > 0 and rng.random() < p_stay:
            next_c = curr_c
        else:
            avail = [int(c) for c in classes if len(pools[int(c)]) > 0]
            others = [c for c in avail if c != curr_c]
            cand = others if len(others) > 0 else avail
            weights = np.array([len(pools[c]) for c in cand], dtype=np.float64)
            weights /= weights.sum()
            next_c = int(rng.choice(cand, p=weights))
        order[i] = pools[next_c].popleft()
        curr_c = next_c

    validate_permutation(order, n)
    return order


def build_dirichlet_temporal_stream(
    targets: np.ndarray,
    num_chunks: int = 50,
    alpha: float = 0.1,
    seed: int = 42,
) -> np.ndarray:
    """Axis B: Chunked Dirichlet temporal class-skew stream without replacement."""
    if int(num_chunks) < 1:
        raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
    if not np.isfinite(float(alpha)) or float(alpha) <= 0.0:
        raise ValueError(f"alpha must be finite and > 0, got {alpha}")
    t = _as_1d_int64_targets(targets)
    rng = np.random.default_rng(seed)
    classes = np.unique(t)
    num_cls = len(classes)
    pools: Dict[int, deque[int]] = {}
    for c in classes:
        idx = np.where(t == c)[0]
        rng.shuffle(idx)
        pools[int(c)] = deque(idx.tolist())

    n_total = len(t)
    base, rem = divmod(n_total, int(num_chunks))
    chunk_sizes = [base + (1 if k < rem else 0) for k in range(int(num_chunks))]

    order = np.empty(n_total, dtype=np.int64)
    cursor = 0
    for sz in chunk_sizes:
        if sz == 0:
            continue
        base_probs = rng.dirichlet(np.full(num_cls, float(alpha), dtype=np.float64))
        if not np.isfinite(base_probs).all() or base_probs.sum() <= 0.0:
            # Guard against extreme small-alpha underflow to all zeros / NaN
            base_probs = np.zeros(num_cls, dtype=np.float64)
            avail_idx = np.flatnonzero([len(pools[int(c)]) > 0 for c in classes])
            pick_idx = int(rng.choice(avail_idx)) if avail_idx.size > 0 else int(rng.integers(0, num_cls))
            base_probs[pick_idx] = 1.0
        for _ in range(sz):
            avail_mask = np.array([len(pools[int(c)]) > 0 for c in classes], dtype=bool)
            probs = np.where(avail_mask, base_probs, 0.0)
            s = float(probs.sum())
            if not np.isfinite(s) or s <= 0.0:
                probs = avail_mask.astype(np.float64)
                s = float(probs.sum())
            probs /= s
            pick_c = int(rng.choice(classes, p=probs))
            order[cursor] = pools[pick_c].popleft()
            cursor += 1

    validate_permutation(order, n_total)
    return order


@torch.no_grad()
def build_feature_walk_stream(
    features: torch.Tensor,
    targets: np.ndarray,
    p_stay_class: float = 0.95,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Axis C: Intra-class cosine nearest-neighbor walk + inter-class Markov transitions."""
    if not (0.0 <= float(p_stay_class) <= 1.0):
        raise ValueError(f"p_stay_class must be in [0.0, 1.0], got {p_stay_class}")
    t = _as_1d_int64_targets(targets)
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError("features must be a 2D torch.Tensor of shape [N, d0]")
    if features.shape[0] != len(t):
        raise ValueError(
            f"features length ({features.shape[0]}) does not match targets length ({len(t)})"
        )

    rng = np.random.default_rng(seed)
    target_dev = device if device is not None else features.device
    z = F.normalize(features.detach().to(device=target_dev, dtype=torch.float32), p=2, dim=1)
    classes = np.unique(t)
    class_walks: Dict[int, deque[int]] = {}

    neg_inf = float("-inf")
    for c in classes:
        idx = np.where(t == c)[0]
        m = len(idx)
        idx_t = torch.from_numpy(idx).to(device=target_dev, dtype=torch.long)
        zc = z.index_select(0, idx_t)
        sim = zc @ zc.T  # [m, m]; for CIFAR-10 m=5000 (~100 MB FP32)
        visited = torch.zeros(m, dtype=torch.bool, device=target_dev)
        cur = int(rng.integers(0, m))
        seq = [0] * m
        for step in range(m):
            seq[step] = int(idx[cur])
            visited[cur] = True
            if step + 1 < m:
                row = sim[cur].masked_fill(visited, neg_inf)
                cur = int(torch.argmax(row).item())
        # Release per-class similarity matrix immediately to bound peak memory
        del sim, zc, visited, idx_t
        class_walks[int(c)] = deque(seq)

    n = len(t)
    order = np.empty(n, dtype=np.int64)
    curr_c = int(rng.choice(classes))
    for i in range(n):
        if len(class_walks[curr_c]) > 0 and rng.random() < p_stay_class:
            next_c = curr_c
        else:
            avail = [int(c) for c in classes if len(class_walks[int(c)]) > 0]
            others = [c for c in avail if c != curr_c]
            cand = others if len(others) > 0 else avail
            weights = np.array([len(class_walks[c]) for c in cand], dtype=np.float64)
            weights /= weights.sum()
            next_c = int(rng.choice(cand, p=weights))
        order[i] = class_walks[next_c].popleft()
        curr_c = next_c

    validate_permutation(order, n)
    return order


def build_stream_order(
    stream_type: StreamType,
    targets: np.ndarray,
    stream_param: float = 0.0,
    seed: int = 42,
    features: Optional[torch.Tensor] = None,
    num_chunks: int = 50,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Unified dispatcher for all 4 permutation-preserving continual stream types."""
    t = _as_1d_int64_targets(targets)
    st = stream_type.lower()
    if st == "iid":
        order = build_iid_stream(t, seed=seed)
    elif st == "markov_burst":
        order = build_markov_burst_stream(t, p_stay=float(stream_param), seed=seed)
    elif st == "dirichlet_temporal":
        order = build_dirichlet_temporal_stream(
            t, num_chunks=num_chunks, alpha=float(stream_param), seed=seed
        )
    elif st == "feature_walk":
        if features is None:
            raise ValueError("feature_walk requires `features: torch.Tensor [N, d0]`")
        order = build_feature_walk_stream(
            features=features,
            targets=t,
            p_stay_class=float(stream_param),
            seed=seed,
            device=device,
        )
    else:
        raise ValueError(
            f"Unsupported stream_type: {stream_type!r}. "
            "Choose from 'iid', 'markov_burst', 'dirichlet_temporal', 'feature_walk'."
        )
    validate_permutation(order, len(t))
    return order


@torch.no_grad()
def apply_static_frame_jitter(
    H: torch.Tensor,
    y: torch.Tensor,
    order: np.ndarray,
    repeat_m: int = 1,
    noise_std: float = 0.01,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Optional Axis C overlay: index by `order`, then repeat each frame `repeat_m` times with jitter.

    When `repeat_m == 1`, returns `(H[order], y[order])` without adding noise.
    Does not mutate `order` and leaves the core permutation contract intact.
    """
    if int(repeat_m) < 1:
        raise ValueError(f"repeat_m must be >= 1, got {repeat_m}")
    validate_permutation(order, H.shape[0])
    idx_t = torch.from_numpy(order).to(device=H.device, dtype=torch.long)
    H_ord = H.index_select(0, idx_t)
    y_ord = y.index_select(0, idx_t.to(device=y.device))
    if int(repeat_m) == 1:
        return H_ord, y_ord

    H_rep = H_ord.repeat_interleave(int(repeat_m), dim=0)
    y_rep = y_ord.repeat_interleave(int(repeat_m), dim=0)
    if float(noise_std) > 0.0:
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        noise = torch.randn(H_rep.shape, generator=gen, dtype=torch.float32) * float(noise_std)
        # Keep the first frame of every burst unperturbed, jitter subsequent near-duplicate frames
        noise[0 :: int(repeat_m)] = 0.0
        H_rep = H_rep + noise.to(device=H_rep.device, dtype=H_rep.dtype)
    return H_rep, y_rep


@torch.no_grad()
def apply_feature_domain_drift(
    H: torch.Tensor,
    drift_strength: float = 0.0,
    noise_max: float = 0.0,
    seed: int = 42,
) -> torch.Tensor:
    """Optional Axis D overlay: linear-ramp feature-space drift + increasing Gaussian noise over time t.

    When `drift_strength == 0.0` and `noise_max == 0.0`, returns `H` unchanged.
    """
    if float(drift_strength) == 0.0 and float(noise_max) == 0.0:
        return H
    n, d = H.shape
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    ramp = torch.linspace(0.0, 1.0, steps=n, dtype=torch.float32).unsqueeze(1)  # [N, 1]
    out = H.clone()
    if float(drift_strength) != 0.0:
        direction = torch.randn((1, d), generator=gen, dtype=torch.float32)
        direction = direction / direction.norm(p=2).clamp(min=1e-12)
        shift = (ramp * float(drift_strength)) * direction
        out = out + shift.to(device=H.device, dtype=H.dtype)
    if float(noise_max) > 0.0:
        noise = torch.randn((n, d), generator=gen, dtype=torch.float32) * (ramp * float(noise_max))
        out = out + noise.to(device=H.device, dtype=H.dtype)
    return out
