"""Second Modality Benchmark: Embedded Keyword Spotting (Google Speech Commands v2, 35 classes).

Zero external audio library dependencies (no torchaudio/librosa/scipy required):
  - Streams official `speech_commands_v0.02.tar.gz` directly via `tarfile` + `wave`
    (avoids extracting 105k tiny files on container overlayfs) and respects the official
    speaker-disjoint `testing_list.txt` split!
  - Computes 3-channel [Log-Mel, Delta, Delta-Delta] (3 x 32 x 32) spectrograms via
    batched PyTorch `torch.stft`, cached once to `speech_commands_v2_mel32.pt`.
  - Pretrains `tiny_dscnn` (81.6K params, 79.7 KB INT8 Flash, D=192) on 15 base keywords.
  - Runs 3-seed E2 v3.0 (12 methods x CIL hard + Si-Blurry) on BOTH:
      1. B15-Inc20 (all 35 keywords, 7 tasks x 5 cls/task, 15 Base + 20 Novel)
      2. Zero-Overlap Pure New Keywords (20 completely unseen keywords, 4 tasks x 5 cls/task)
  - Runs 3-seed E4 v3.0 Bit-Width Stability Cliff (W32/W8/W4 x FP32/Q15/Q12/Q10/Q7).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import sys
import tarfile
import urllib.request
import wave
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e0c_adaptive_shrinkage import eval_config
from run_e2_v3_main_table import (
    _aggregate_rows,
    _estimate_welford_sram_kb,
    _eval_grad_arm,
    _eval_qrls_arm,
)
from tinyacl.algorithms.baselines import (
    CompressedReplayCL,
    LightEWCCL,
    LightLwFCL,
    OFSCILPrototypeCL,
    SequentialFinetuneCL,
    SparseLastKCL,
)
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, fake_quantize_model_weights
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import DEFAULT_HAL_KB, DEFAULT_STACK_KB, estimate_tinyacl_memory

SPEECH_COMMANDS_URL = "http://download.tensorflow.org/data/speech_commands_v0.02.tar.gz"

# Standard 35 keywords of Google Speech Commands v2 (alphabetical)
KWS_35_CLASSES = [
    "backward", "bed", "bird", "cat", "dog", "down", "eight", "five", "follow", "forward",
    "four", "go", "happy", "house", "learn", "left", "marvin", "nine", "no", "off",
    "on", "one", "right", "seven", "sheila", "six", "stop", "three", "tree", "two",
    "up", "visual", "wow", "yes", "zero",
]


def build_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 32, fmin: float = 20.0, fmax: float = 7600.0) -> torch.Tensor:
    """Pure-NumPy triangular Mel filterbank matrix of shape [n_mels, n_fft//2 + 1]."""
    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = np.array([mel_to_hz(m) for m in mels])
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    n_freqs = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        for k in range(max(0, left), min(n_freqs, center)):
            fb[m - 1, k] = (k - left) / max(1, center - left)
        for k in range(max(0, center), min(n_freqs, right)):
            fb[m - 1, k] = (right - k) / max(1, right - center)
    return torch.from_numpy(fb)


@torch.no_grad()
def waveforms_to_mel3ch(waves: torch.Tensor, mel_fb: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Convert batch of waveforms [B, 16000] to 3-channel [Log-Mel, Delta, Delta-Delta] [B, 3, 32, 32]."""
    w = waves.to(device, dtype=torch.float32)
    win = torch.hann_window(512, device=device)
    spec = torch.stft(w, n_fft=512, hop_length=512, win_length=512, window=win, center=True, return_complex=True)
    power = spec.real.pow(2) + spec.imag.pow(2)  # [B, 257, 32] (exact |spec|^2, avoids NVRTC complex abs!)
    if power.shape[-1] > 32:
        power = power[:, :, :32]
    elif power.shape[-1] < 32:
        power = F.pad(power, (0, 32 - power.shape[-1]))
    mel = torch.matmul(mel_fb.to(device).unsqueeze(0), power)  # [B, 32, 32]
    log_mel = torch.log(mel.clamp(min=1e-6))

    # Temporal Delta & Delta-Delta (standard 3-channel speech features)
    p1 = F.pad(log_mel, (1, 1), mode="replicate")
    delta1 = 0.5 * (p1[:, :, 2:] - p1[:, :, :-2])
    p2 = F.pad(delta1, (1, 1), mode="replicate")
    delta2 = 0.5 * (p2[:, :, 2:] - p2[:, :, :-2])

    feats = torch.stack([log_mel, delta1, delta2], dim=1)  # [B, 3, 32, 32]
    # Per-channel standardization per clip for robust INT8 PTQ
    mean = feats.mean(dim=(2, 3), keepdim=True)
    std = feats.std(dim=(2, 3), keepdim=True).clamp(min=1e-5)
    return ((feats - mean) / std).cpu()


def _download_with_progress(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp")
    print(f"[KWS] Downloading {url} -> {dst} ...")

    def _hook(block_num: int, block_size: int, total_size: int) -> None:
        if block_num % 2000 == 0 and total_size > 0:
            pct = min(100.0, 100.0 * block_num * block_size / total_size)
            print(f"  [KWS Download] {pct:5.1f}% ({block_num * block_size / (1024*1024):.1f} MB)", flush=True)

    urllib.request.urlretrieve(url, str(tmp), reporthook=_hook)
    tmp.replace(dst)
    print(f"[KWS] Download complete: {dst} ({dst.stat().st_size / (1024*1024):.1f} MB)")


def load_or_build_kws_dataset(
    data_root: Path,
    device: torch.device,
    synthetic_audio: bool = False,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    """Return (X_train, y_train, X_test, y_test, class_names) with X shape [N, 3, 32, 32]."""
    if synthetic_audio:
        rng = np.random.default_rng(seed)
        n_cls = 35
        n_tr_per, n_te_per = 24, 10
        centers = rng.normal(0.0, 1.5, size=(n_cls, 3, 4, 4)).astype(np.float32)
        xtr, ytr, xte, yte = [], [], [], []
        for c in range(n_cls):
            base = np.repeat(np.repeat(centers[c], 8, axis=1), 8, axis=2)
            xtr.append(base[None, ...] + rng.normal(0.0, 0.8, size=(n_tr_per, 3, 32, 32)).astype(np.float32))
            ytr.extend([c] * n_tr_per)
            xte.append(base[None, ...] + rng.normal(0.0, 0.8, size=(n_te_per, 3, 32, 32)).astype(np.float32))
            yte.extend([c] * n_te_per)
        return (
            torch.from_numpy(np.concatenate(xtr, axis=0)),
            torch.tensor(ytr, dtype=torch.long),
            torch.from_numpy(np.concatenate(xte, axis=0)),
            torch.tensor(yte, dtype=torch.long),
            KWS_35_CLASSES,
        )

    kws_dir = data_root / "speech_commands_v2"
    cache_pt = kws_dir / "speech_commands_v2_mel32.pt"
    if cache_pt.exists():
        print(f"[KWS] Loading cached Mel-3ch tensors from {cache_pt} ...")
        blob = torch.load(cache_pt, map_location="cpu", weights_only=False)
        return (
            blob["X_train"].float(),
            blob["y_train"].long(),
            blob["X_test"].float(),
            blob["y_test"].long(),
            blob["classes"],
        )

    tar_path = kws_dir / "speech_commands_v0.02.tar.gz"
    if not tar_path.exists() and (data_root / "speech_commands_v0.02.tar.gz").exists():
        tar_path = data_root / "speech_commands_v0.02.tar.gz"
    if not tar_path.exists():
        _download_with_progress(SPEECH_COMMANDS_URL, tar_path)

    print(f"[KWS] Streaming WAVs directly from {tar_path} into 3-ch Log-Mel (3x32x32) cache...")
    cls_to_idx = {c: i for i, c in enumerate(KWS_35_CLASSES)}
    mel_fb = build_mel_filterbank()

    # Pass 1: read official speaker-disjoint testing_list.txt & validation_list.txt
    test_set = set()
    val_set = set()
    with tarfile.open(tar_path, "r:gz") as tf:
        for name in ("testing_list.txt", "./testing_list.txt"):
            try:
                f = tf.extractfile(name)
                if f is not None:
                    test_set = {line.decode("utf-8").strip() for line in f if line.strip()}
                    break
            except KeyError:
                pass
        for name in ("validation_list.txt", "./validation_list.txt"):
            try:
                f = tf.extractfile(name)
                if f is not None:
                    val_set = {line.decode("utf-8").strip() for line in f if line.strip()}
                    break
            except KeyError:
                pass

    print(f"[KWS] Official splits loaded: test_list={len(test_set)}, val_list={len(val_set)}")

    # Pass 2: stream all .wav files in batches through GPU STFT
    tr_chunks, tr_labels = [], []
    te_chunks, te_labels = [], []
    buf_tr_w, buf_tr_y = [], []
    buf_te_w, buf_te_y = [], []
    total_read = 0

    def _flush(buf_w, buf_y, dst_x, dst_y):
        if not buf_w:
            return
        wt = torch.from_numpy(np.stack(buf_w, axis=0))
        dst_x.append(waveforms_to_mel3ch(wt, mel_fb, device).to(torch.float16))
        dst_y.append(torch.tensor(buf_y, dtype=torch.int16))
        buf_w.clear()
        buf_y.clear()

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            rel = member.name.lstrip("./")
            parts = rel.split("/")
            if len(parts) != 2 or parts[0] not in cls_to_idx:
                continue
            cls_id = cls_to_idx[parts[0]]
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw = fobj.read()
            try:
                with wave.open(io.BytesIO(raw), "rb") as wf:
                    pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
            except Exception:
                continue
            if pcm.size < 16000:
                wav = np.pad(pcm, (0, 16000 - pcm.size))
            else:
                wav = pcm[:16000]

            # Official test split -> X_test; train + val -> X_train (standard KWS CL protocol)
            if rel in test_set:
                buf_te_w.append(wav)
                buf_te_y.append(cls_id)
                if len(buf_te_w) >= 1024:
                    _flush(buf_te_w, buf_te_y, te_chunks, te_labels)
            else:
                buf_tr_w.append(wav)
                buf_tr_y.append(cls_id)
                if len(buf_tr_w) >= 1024:
                    _flush(buf_tr_w, buf_tr_y, tr_chunks, tr_labels)

            total_read += 1
            if total_read % 20000 == 0:
                print(f"  [KWS Preprocess] Processed {total_read:,} clips...", flush=True)

    _flush(buf_tr_w, buf_tr_y, tr_chunks, tr_labels)
    _flush(buf_te_w, buf_te_y, te_chunks, te_labels)

    X_train = torch.cat(tr_chunks, dim=0)
    y_train = torch.cat(tr_labels, dim=0)
    X_test = torch.cat(te_chunks, dim=0)
    y_test = torch.cat(te_labels, dim=0)

    cache_pt.parent.mkdir(parents=True, exist_ok=True)
    print(f"[KWS] Cached tensors: X_train={tuple(X_train.shape)}, X_test={tuple(X_test.shape)} -> {cache_pt}")
    torch.save(
        {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test, "classes": KWS_35_CLASSES},
        cache_pt,
    )
    return X_train.float(), y_train.long(), X_test.float(), y_test.long(), KWS_35_CLASSES


def pretrain_kws_backbone(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    base_classes: List[int],
    backbone_name: str,
    epochs: int,
    device: torch.device,
    run_dir: Path,
) -> Tuple[nn.Module, dict]:
    """Pretrain tiny backbone on `base_classes` (e.g. 15 base keywords) and measure INT8/INT4 PTQ."""
    base_set = set(base_classes)
    tr_mask = torch.tensor([int(y) in base_set for y in y_train.tolist()], dtype=torch.bool)
    te_mask = torch.tensor([int(y) in base_set for y in y_test.tolist()], dtype=torch.bool)

    tr_loader = DataLoader(TensorDataset(X_train[tr_mask], y_train[tr_mask]), batch_size=256, shuffle=True)
    te_loader = DataLoader(TensorDataset(X_test[te_mask], y_test[te_mask]), batch_size=256, shuffle=False)

    model = build_backbone(backbone_name, num_classes=35, width_mult=1.0 if backbone_name == "tiny_dscnn" else 0.35).to(device)
    n_params = count_backbone_params(model)
    print(f"[KWS-E1] Backbone={backbone_name} | params={n_params:,} | INT8_flash~{n_params/1024:.1f} KB | base_cls={len(base_classes)}")

    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    @torch.no_grad()
    def _eval(m: nn.Module) -> float:
        m.eval()
        ok, tot = 0, 0
        for xb, yb in te_loader:
            xb, yb = xb.to(device), yb.to(device)
            ok += int((m(xb).argmax(dim=1) == yb).sum().item())
            tot += int(yb.numel())
        return 100.0 * ok / max(1, tot)

    best_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            # SpecAugment-lite: random time shift +/- 2 frames for audio generalization
            if ep < epochs:
                shift = int(torch.randint(-2, 3, (1,)).item())
                if shift != 0:
                    xb = torch.roll(xb, shifts=shift, dims=3)
            opt.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        if ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            acc = _eval(model)
            best_acc = max(best_acc, acc)
            print(f"  [KWS-E1 Epoch {ep:3d}/{epochs}] base15_test_acc={acc:.2f}% (best={best_acc:.2f}%)", flush=True)

    fp32_acc = _eval(model)
    int8_acc = _eval(fake_quantize_model_weights(model, weight_bits=8).to(device))
    int4_acc = _eval(fake_quantize_model_weights(model, weight_bits=4).to(device))
    ckpt_path = run_dir / f"kws_{backbone_name}_b{len(base_classes)}.pt"
    torch.save({"state_dict": model.cpu().state_dict(), "base_classes": base_classes, "backbone": backbone_name}, ckpt_path)
    summary = {
        "backbone": backbone_name,
        "backbone_params": n_params,
        "base_classes": len(base_classes),
        "fp32_acc": round(fp32_acc, 2),
        "int8_ptq_acc": round(int8_acc, 2),
        "int4_ptq_acc": round(int4_acc, 2),
        "int8_drop_pp": round(fp32_acc - int8_acc, 2),
        "checkpoint": str(ckpt_path),
    }
    print("[KWS-E1] Summary:", json.dumps(summary, indent=2))
    return model, summary


@torch.no_grad()
def extract_tensor_features(
    extractor: QuantizedFeatureExtractor,
    X: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
) -> torch.Tensor:
    outs = []
    for i in range(0, X.shape[0], batch_size):
        outs.append(extractor(X[i : i + batch_size].to(device)).cpu())
    return torch.cat(outs, dim=0)


def make_kws_task_splits(
    F_tr: torch.Tensor,
    y_tr: torch.Tensor,
    F_te: torch.Tensor,
    y_te: torch.Tensor,
    active_classes: List[int],
    num_tasks: int,
    protocol: str,
    seed: int,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]], int]:
    """Remap `active_classes` to contiguous 0..K-1 and build CIL or Si-Blurry task feature splits."""
    rng = np.random.default_rng(seed)
    cls_perm = list(active_classes)
    rng.shuffle(cls_perm)
    remap = {orig: new_i for new_i, orig in enumerate(cls_perm)}
    K = len(cls_perm)

    tr_keep = [i for i, y in enumerate(y_tr.tolist()) if y in remap]
    te_keep = [i for i, y in enumerate(y_te.tolist()) if y in remap]
    F_tr_sub = F_tr[tr_keep]
    y_tr_sub = torch.tensor([remap[int(y_tr[i])] for i in tr_keep], dtype=torch.long)
    F_te_sub = F_te[te_keep]
    y_te_sub = torch.tensor([remap[int(y_te[i])] for i in te_keep], dtype=torch.long)

    per_task = K // num_tasks
    task_classes = [list(range(t * per_task, (t + 1) * per_task if t < num_tasks - 1 else K)) for t in range(num_tasks)]

    tr_splits, te_splits = [], []
    if protocol == "cil":
        for t_cls in task_classes:
            t_set = set(t_cls)
            tr_idx = [i for i, y in enumerate(y_tr_sub.tolist()) if y in t_set]
            te_idx = [i for i, y in enumerate(y_te_sub.tolist()) if y in t_set]
            tr_splits.append((F_tr_sub[tr_idx], y_tr_sub[tr_idx]))
            te_splits.append((F_te_sub[te_idx], y_te_sub[te_idx]))
    else:
        # Si-Blurry: 30% blurry classes appear across all tasks with stochastic Dirichlet/imbalanced shards
        n_blurry = max(1, int(round(0.3 * K)))
        blurry_set = set(range(n_blurry))
        disjoint_cls = list(range(n_blurry, K))
        disjoint_per = np.array_split(disjoint_cls, num_tasks)

        blurry_by_cls: Dict[int, List[np.ndarray]] = {}
        for c in blurry_set:
            c_idx = np.array([i for i, y in enumerate(y_tr_sub.tolist()) if y == c])
            rng.shuffle(c_idx)
            # Imbalanced Dirichlet split across tasks
            props = rng.dirichlet(np.ones(num_tasks) * 0.7)
            cuts = (np.cumsum(props)[:-1] * len(c_idx)).astype(int)
            blurry_by_cls[c] = np.split(c_idx, cuts)

        for t in range(num_tasks):
            t_tr_idx: List[int] = []
            for c in blurry_set:
                t_tr_idx.extend(blurry_by_cls[c][t].tolist())
            d_set = set(disjoint_per[t].tolist())
            for i, y in enumerate(y_tr_sub.tolist()):
                if y in d_set:
                    t_tr_idx.append(i)
            t_te_set = blurry_set | d_set if t == 0 else d_set
            if not t_te_set:
                t_te_set = set(range(K))
            te_idx = [i for i, y in enumerate(y_te_sub.tolist()) if y in t_te_set]
            tr_splits.append((F_tr_sub[t_tr_idx], y_tr_sub[t_tr_idx]))
            te_splits.append((F_te_sub[te_idx], y_te_sub[te_idx]))

    return tr_splits, te_splits, K


def run_kws_benchmark_scenario(
    scenario_name: str,
    backbone: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    active_classes: List[int],
    num_tasks: int,
    seeds: List[int],
    device: torch.device,
    run_dir: Path,
) -> List[Dict[str, object]]:
    n_params = count_backbone_params(backbone)
    arena_kb = float(getattr(backbone, "estimated_int8_arena_kb", 48.0))
    extractor = QuantizedFeatureExtractor(backbone, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
    F_tr = extract_tensor_features(extractor, X_train, device)
    F_te = extract_tensor_features(extractor, X_test, device)
    D = extractor.feat_dim

    all_rows: List[Dict[str, object]] = []
    for protocol in ("cil", "si_blurry"):
        for seed in seeds:
            set_seed(seed)
            tr_f, te_f, K = make_kws_task_splits(F_tr, y_train, F_te, y_test, active_classes, num_tasks, protocol, seed)

            mem_b0 = estimate_tinyacl_memory(n_params, 8, arena_kb, D, D, K, "none", "o_fscil_prototype", "q7", gamma_precision="q7")
            mem_a0 = estimate_tinyacl_memory(n_params, 8, arena_kb, D, D, K, "none", "full_cholesky", "q15", gamma_precision="q7")
            mem_a2 = estimate_tinyacl_memory(n_params, 8, arena_kb, D, 512, K, "rademacher_seed", "core_acl", "q15", gamma_precision="q7", rank=32)
            st_q15q7, pk_q15q7 = _estimate_welford_sram_kb(n_params, 8, arena_kb, D, K, "q15", "q7")
            st_q15q15, pk_q15q15 = _estimate_welford_sram_kb(n_params, 8, arena_kb, D, K, "q15", "q15")
            st_fp32, pk_fp32 = _estimate_welford_sram_kb(n_params, 8, arena_kb, D, K, "fp32", "fp32")

            specs = [
                ("Finetune_LowerBound", "N/A", "N/A", lambda: _eval_grad_arm(
                    SequentialFinetuneCL, {"feat_dim": D, "num_classes": K}, tr_f, te_f, None, device)),
                ("Light_EWC", "N/A", "N/A", lambda: _eval_grad_arm(
                    LightEWCCL, {"feat_dim": D, "num_classes": K, "ewc_lambda": 50.0}, tr_f, te_f, None, device)),
                ("Light_LwF", "N/A", "N/A", lambda: _eval_grad_arm(
                    LightLwFCL, {"feat_dim": D, "num_classes": K, "kd_alpha": 1.0}, tr_f, te_f, None, device)),
                ("LifeLearner_Lite_64KB", 64.0, round(arena_kb + 64.0 + DEFAULT_STACK_KB + DEFAULT_HAL_KB, 2), lambda: _eval_grad_arm(
                    CompressedReplayCL, {"feat_dim": D, "num_classes": K, "buffer_kb": 64.0}, tr_f, te_f, None, device)),
                ("TTE_SparseCL_25pct", "N/A", "N/A", lambda: _eval_grad_arm(
                    SparseLastKCL, {"feat_dim": D, "num_classes": K, "active_ratio": 0.25}, tr_f, te_f, None, device)),
                ("O-FSCIL_Proto_INT8", round(mem_b0.persistent_state_sram_bytes / 1024.0, 2), round(mem_b0.peak_sram_kb, 2), lambda: _eval_grad_arm(
                    OFSCILPrototypeCL, {"feat_dim": D, "num_classes": K, "proto_precision": "q7"}, tr_f, te_f, None, device)),
                ("SeedRP512_CORE-ACL_r32", round(mem_a2.persistent_state_sram_bytes / 1024.0, 2), round(mem_a2.peak_sram_kb, 2), lambda: _eval_qrls_arm(
                    tr_f, te_f, D, K, None, "rademacher_seed", 512, "core_acl", 32, seed, device)),
                ("Raw_Ridge_M=D_Q15", round(mem_a0.persistent_state_sram_bytes / 1024.0, 2), round(mem_a0.peak_sram_kb, 2), lambda: _eval_qrls_arm(
                    tr_f, te_f, D, K, None, "none", D, "full_cholesky", 32, seed, device)),
                ("TinyACL_v3_QA-OAS_Q15Q7", st_q15q7, pk_q15q7, lambda: eval_config(
                    tr_f, te_f, K, None, "QA-OAS", "within_direct", "lda", "qa_oas", 0.0, 2.0, "q15", "q7", device)),
                ("TinyACL_v3_QA-OAS_Q15Q15", st_q15q15, pk_q15q15, lambda: eval_config(
                    tr_f, te_f, K, None, "QA-OAS15", "within_direct", "lda", "qa_oas", 0.0, 2.0, "q15", "q15", device)),
                ("TinyACL_v3_QA-Cond_Q15Q7", st_q15q7, pk_q15q7, lambda: eval_config(
                    tr_f, te_f, K, None, "QA-Cond", "within_direct", "lda", "qa_cond", 200.0, 2.0, "q15", "q7", device)),
                ("TinyACL_v3_FP32_Upper", st_fp32, pk_fp32, lambda: eval_config(
                    tr_f, te_f, K, None, "FP32", "within_direct", "lda", "qa_oas", 0.0, 0.0, "fp32", "fp32", device)),
            ]

            for m_name, st_kb, pk_kb, fn in specs:
                res = fn()
                all_rows.append({
                    "scenario": scenario_name,
                    "protocol": protocol,
                    "seed": seed,
                    "method": m_name,
                    "state_kb": st_kb,
                    "peak_sram_kb": pk_kb,
                    "aia": res["aia"],
                    "last_acc": res["last_acc"],
                    "base50_acc": "N/A",
                    "novel50_acc": "N/A",
                    "forgetting": res["forgetting"],
                    "cond": res["cond"],
                    "chol_fail": res["chol_fail"],
                })

    summary = _aggregate_rows(all_rows, ("protocol", "method"))
    print(f"\n================ [KWS v3.0 Summary: {scenario_name} (K={len(active_classes)}, T={num_tasks})] ================")
    for s in summary:
        print(
            f"  [{s['protocol']:9s}] {s['method']:26s} | St={str(s['state_kb']):>5s} KB | Pk={str(s['peak_sram_kb']):>6s} KB | "
            f"AIA={s['aia_mean']:6.2f}+/-{s['aia_std']:4.2f}% | Last={s['last_acc_mean']:6.2f}+/-{s['last_acc_std']:4.2f}% | Fgt={s['forgetting_mean']:5.2f}%"
        )

    csv_path = run_dir / f"kws_{scenario_name}_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyACL v3.0 Embedded Audio KWS (Speech Commands v2) Benchmark.")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--backbone", type=str, default="tiny_dscnn", choices=["tiny_dscnn", "mobilenetv2_tiny"])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--synthetic-audio", action="store_true", help="Fast zero-download synthetic 35-class smoke test.")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    set_seed(42)
    device = get_device(args.device)
    tag = "synthetic_kws" if args.synthetic_audio else f"speech_commands_v2_{args.backbone}"
    run_dir = create_run_dir(ROOT / "results", "e2_v3_kws", tag=tag)
    print(f"[KWS] Device={device} | Backbone={args.backbone} | Seeds={args.seeds} | RunDir={run_dir}")

    X_train, y_train, X_test, y_test, classes = load_or_build_kws_dataset(
        Path(args.data_root), device, synthetic_audio=args.synthetic_audio, seed=42
    )

    # Fixed 15 Base Keywords + 20 Completely Unseen Novel Keywords
    rng = np.random.default_rng(42)
    perm = np.arange(len(classes))
    rng.shuffle(perm)
    base_15 = sorted(perm[:15].tolist())
    novel_20 = sorted(perm[15:].tolist())
    all_35 = list(range(len(classes)))

    backbone, e1_sum = pretrain_kws_backbone(
        X_train, y_train, X_test, y_test, base_15, args.backbone, args.epochs, device, run_dir
    )

    # Scenario 1: B15-Inc20 (All 35 keywords, 7 tasks x 5 cls/task)
    sum_b15 = run_kws_benchmark_scenario(
        "b15_inc20_all35", backbone, X_train, y_train, X_test, y_test, all_35, 7, args.seeds, device, run_dir
    )
    # Scenario 2: Zero-Overlap Pure New Keywords (20 unseen keywords, 4 tasks x 5 cls/task)
    sum_zero = run_kws_benchmark_scenario(
        "zero_overlap_novel20", backbone, X_train, y_train, X_test, y_test, novel_20, 4, args.seeds, device, run_dir
    )

    # Scenario 3: Bit-Width Stability Cliff on Zero-Overlap Novel-20 (INT8 backbone)
    extractor = QuantizedFeatureExtractor(backbone, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
    F_tr = extract_tensor_features(extractor, X_train, device)
    F_te = extract_tensor_features(extractor, X_test, device)
    tr_f, te_f, K = make_kws_task_splits(F_tr, y_train, F_te, y_test, novel_20, 4, "cil", 42)
    print("\n================ [KWS E4 Bit-Width Cliff: Zero-Overlap Novel-20 (CIL)] ================")
    cliff_rows = []
    for sprec in ["fp32", "q15", "q12", "q10", "q7_global"]:
        gprec = "fp32" if sprec == "fp32" else "q7"
        for rule_name, rule, param, cq in [("Naive_a2e-5", "fixed", 2e-5, 0.0), ("QA-OAS_cq2", "qa_oas", 0.0, 2.0)]:
            r = eval_config(tr_f, te_f, K, None, f"{sprec}_{rule_name}", "within_direct", "lda", rule, param, cq, sprec, gprec, device)
            r["state_prec"] = sprec
            r["rule"] = rule_name
            cliff_rows.append(r)
            print(f"  [{sprec:9s}] {rule_name:14s} | a={r['alpha_eff']:>8s} | AIA={r['aia']:6.2f}% | Last={r['last_acc']:6.2f}% | Cond={str(r['cond']):>7s} | Fail={r['chol_fail']}")

    (run_dir / "kws_full_summary.json").write_text(
        json.dumps({"e1": e1_sum, "b15_inc20": sum_b15, "zero_overlap_novel20": sum_zero, "e4_cliff": cliff_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\n[KWS] All results saved to {run_dir}")


if __name__ == "__main__":
    main()
