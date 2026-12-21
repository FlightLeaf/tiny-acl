"""Helium A Unit Tests: autocorrelated stream permutations, statistics, overlays, and feature cache schema."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import cache_features
from tinyacl.data.autocorr_streams import (
    apply_feature_domain_drift,
    apply_static_frame_jitter,
    build_dirichlet_temporal_stream,
    build_feature_walk_stream,
    build_iid_stream,
    build_markov_burst_stream,
    build_stream_order,
    validate_permutation,
)


def _mean_run_length(labels: np.ndarray) -> float:
    runs = []
    cur = 1
    for i in range(1, len(labels)):
        if labels[i] == labels[i - 1]:
            cur += 1
        else:
            runs.append(cur)
            cur = 1
    runs.append(cur)
    return float(np.mean(runs))


def _mean_chunk_entropy(labels: np.ndarray, num_chunks: int) -> float:
    chunks = np.array_split(labels, num_chunks)
    entropies = []
    for ch in chunks:
        _, counts = np.unique(ch, return_counts=True)
        p = counts / counts.sum()
        entropies.append(float(-np.sum(p * np.log(p + 1e-12))))
    return float(np.mean(entropies))


def _make_clustered_features(n_per_class: int = 80, num_classes: int = 10, dim: int = 32, seed: int = 7):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 2.5, size=(num_classes, dim)).astype(np.float32)
    xs, ys = [], []
    for c in range(num_classes):
        xs.append(centers[c][None, :] + rng.normal(0.0, 0.5, size=(n_per_class, dim)).astype(np.float32))
        ys.append(np.full(n_per_class, c, dtype=np.int64))
    X = torch.from_numpy(np.concatenate(xs, axis=0))
    y = np.concatenate(ys, axis=0)
    return X, y


class TestAutocorrStreamsAndCache(unittest.TestCase):
    def test_all_streams_strict_permutation(self) -> None:
        # Use N=803 (non-divisible by num_chunks=50 and uneven class counts) to test tail safety
        X, y = _make_clustered_features(n_per_class=80, num_classes=10, dim=16, seed=11)
        X = torch.cat([X, X[:3]], dim=0)
        y = np.concatenate([y, np.array([0, 3, 7], dtype=np.int64)])
        n = len(y)

        orders = [
            build_iid_stream(y, seed=42),
            build_markov_burst_stream(y, p_stay=0.10, seed=42),
            build_markov_burst_stream(y, p_stay=0.995, seed=42),
            build_dirichlet_temporal_stream(y, num_chunks=50, alpha=10.0, seed=42),
            build_dirichlet_temporal_stream(y, num_chunks=50, alpha=0.01, seed=42),
            build_feature_walk_stream(X, y, p_stay_class=0.95, seed=42),
            build_stream_order("iid", y, 0.0, seed=42),
            build_stream_order("markov_burst", y, 0.9, seed=42),
            build_stream_order("dirichlet_temporal", y, 0.1, seed=42, num_chunks=37),
            build_stream_order("feature_walk", y, 0.95, seed=42, features=X),
        ]
        for order in orders:
            validate_permutation(order, n)

        with self.assertRaises(ValueError):
            validate_permutation(np.array([0, 0, 2], dtype=np.int64), 3)
        with self.assertRaises(ValueError):
            validate_permutation(np.array([0, 1, 2], dtype=np.int32), 3)

    def test_stream_seed_determinism(self) -> None:
        X, y = _make_clustered_features(n_per_class=50, num_classes=10, dim=16, seed=3)
        for st, param in [
            ("iid", 0.0),
            ("markov_burst", 0.9),
            ("dirichlet_temporal", 0.1),
            ("feature_walk", 0.9),
        ]:
            o1 = build_stream_order(st, y, param, seed=42, features=X)
            o2 = build_stream_order(st, y, param, seed=42, features=X)
            o3 = build_stream_order(st, y, param, seed=101, features=X)
            self.assertTrue(np.array_equal(o1, o2), f"{st} must be deterministic for same seed")
            self.assertFalse(np.array_equal(o1, o3), f"{st} must vary across seeds")

    def test_markov_empirical_burst_monotonicity(self) -> None:
        y = np.repeat(np.arange(10, dtype=np.int64), 500)
        p_grid = [0.10, 0.80, 0.95, 0.99]
        run_lens = [_mean_run_length(y[build_markov_burst_stream(y, p_stay=p, seed=42)]) for p in p_grid]
        for prev, nxt in zip(run_lens, run_lens[1:]):
            self.assertLess(prev, nxt, f"Expected monotonic burst lengths, got {run_lens}")
        self.assertGreater(run_lens[-1], 40.0)

    def test_dirichlet_chunk_entropy_monotonicity(self) -> None:
        y = np.repeat(np.arange(10, dtype=np.int64), 500)
        alphas = [10.0, 1.0, 0.1, 0.01]
        entropies = [
            _mean_chunk_entropy(y[build_dirichlet_temporal_stream(y, num_chunks=50, alpha=a, seed=42)], 50)
            for a in alphas
        ]
        for prev, nxt in zip(entropies, entropies[1:]):
            self.assertGreater(prev, nxt, f"Expected decreasing chunk entropy as alpha shrinks, got {entropies}")

    def test_feature_walk_lag1_cosine_similarity(self) -> None:
        X, y = _make_clustered_features(n_per_class=100, num_classes=10, dim=32, seed=19)
        Z = F.normalize(X, p=2, dim=1)
        ord_iid = build_iid_stream(y, seed=42)
        ord_mk = build_markov_burst_stream(y, p_stay=0.95, seed=42)
        ord_fw = build_feature_walk_stream(X, y, p_stay_class=0.95, seed=42)

        def lag1_cos(order: np.ndarray) -> float:
            zo = Z[torch.from_numpy(order)]
            return float((zo[:-1] * zo[1:]).sum(dim=1).mean().item())

        c_iid, c_mk, c_fw = lag1_cos(ord_iid), lag1_cos(ord_mk), lag1_cos(ord_fw)
        self.assertGreater(c_fw, c_mk)
        self.assertGreater(c_mk, c_iid)

    def test_optional_overlays_contract(self) -> None:
        X, y_np = _make_clustered_features(n_per_class=20, num_classes=5, dim=12, seed=5)
        y = torch.from_numpy(y_np)
        order = build_iid_stream(y_np, seed=42)

        H1, y1 = apply_static_frame_jitter(X, y, order, repeat_m=1, noise_std=0.05, seed=42)
        self.assertTrue(torch.equal(H1, X[torch.from_numpy(order)]))
        self.assertTrue(torch.equal(y1, y[torch.from_numpy(order)]))

        H4, y4 = apply_static_frame_jitter(X, y, order, repeat_m=4, noise_std=0.01, seed=42)
        self.assertEqual(H4.shape, (4 * X.shape[0], X.shape[1]))
        self.assertEqual(y4.shape, (4 * y.shape[0],))
        self.assertTrue(torch.allclose(H4[0], H4[1], atol=0.1))
        self.assertTrue(torch.equal(y4[0::4], y4[1::4]))

        H_noop = apply_feature_domain_drift(H1, drift_strength=0.0, noise_max=0.0, seed=42)
        self.assertIs(H_noop, H1)
        self.assertTrue(torch.equal(H_noop, H1))

        H_drift = apply_feature_domain_drift(H1, drift_strength=1.5, noise_max=0.2, seed=42)
        head_diff = (H_drift[:10] - H1[:10]).norm(dim=1).mean().item()
        tail_diff = (H_drift[-10:] - H1[-10:]).norm(dim=1).mean().item()
        self.assertGreater(tail_diff, head_diff * 5.0)

    def test_cache_features_synthetic_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            argv = [
                str(ROOT / "scripts" / "cache_features.py"),
                "--synthetic",
                "--cache-dir",
                tmpdir,
                "--seed",
                "42",
                "--device",
                "cpu",
            ]
            with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                cache_features.main()

            cache_file = Path(tmpdir) / "mv2_tiny_synthetic_seed42.pt"
            self.assertTrue(cache_file.exists())
            data = torch.load(cache_file, map_location="cpu", weights_only=False)
            for key in ("Z_train", "y_train", "Z_test", "y_test", "num_classes", "seed"):
                self.assertIn(key, data)
            self.assertIn("meta", data)
            self.assertEqual(data["Z_train"].dtype, torch.float32)
            self.assertEqual(data["Z_test"].dtype, torch.float32)
            self.assertEqual(data["y_train"].dtype, torch.int64)
            self.assertEqual(data["y_test"].dtype, torch.int64)
            self.assertEqual(data["Z_train"].shape, (800, 179))
            self.assertEqual(data["Z_test"].shape, (300, 179))
            self.assertEqual(data["num_classes"], 10)
            self.assertEqual(data["seed"], 42)
            self.assertTrue(torch.isfinite(data["Z_train"]).all())
            self.assertTrue(torch.isfinite(data["Z_test"]).all())
            norms = data["Z_train"].norm(p=2, dim=1)
            self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-4))


if __name__ == "__main__":
    unittest.main()
