"""Helium A: Frozen MobileNetV2-Tiny CIFAR-10 feature cache builder.

Extracts `Z_train [N_train, d0]` and `Z_test [N_test, d0]` once using deterministic eval
transforms and atomically saves the `.pt` cache under `/tmp/tiny_acl_cache/` conforming to
CONTRACT.md §2 so all downstream stress-test sweeps run purely on matrix updates.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.data.continual_streams import (
    SyntheticContinualDataset,
    load_deterministic_cifar10,
    make_eval_loader,
)
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.seed import get_device, set_seed

# Disable TF32 for strict IEEE-754 FP32 reproducibility
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEFAULT_CKPT = (
    ROOT
    / "results"
    / "e1_pretrain_cifar10"
    / "20261215_123559_mobilenetv2_tiny_cifar10_b0"
    / "backbone_fp32.pt"
)


def load_ckpt_strict_backbone(backbone: torch.nn.Module, ckpt_path: Path) -> dict:
    """Load frozen backbone weights from checkpoint while ignoring final linear `fc.*` keys."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model_sd = backbone.state_dict()
    filtered = {
        k: v
        for k, v in sd.items()
        if k in model_sd and v.shape == model_sd[k].shape and not k.startswith("fc.")
    }
    expected = sum(1 for k in model_sd if not k.startswith("fc."))
    if len(filtered) < max(1, int(0.9 * expected)):
        raise RuntimeError(
            f"Checkpoint mismatch on {ckpt_path}: loaded {len(filtered)}/{expected} backbone keys"
        )
    backbone.load_state_dict(filtered, strict=False)
    return ckpt if isinstance(ckpt, dict) else {}


@torch.no_grad()
def _extract_split(
    model: torch.nn.Module,
    dataset: torch.utils.data.Dataset,
    batch_size: int,
    num_workers: Optional[int],
    device: torch.device,
    use_quant_wrapper: bool,
    l2_normalize: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    loader = make_eval_loader(dataset, batch_size=batch_size, num_workers=num_workers)
    non_blocking = device.type == "cuda"
    xs, ys = [], []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=non_blocking)
        if use_quant_wrapper:
            feat = model(xb)
        else:
            feat = model.extract_features(xb)
            if l2_normalize:
                feat = F.normalize(feat, p=2, dim=1)
        xs.append(feat.detach().cpu().to(torch.float32))
        ys.append(yb.detach().cpu().to(torch.int64))
    Z = torch.cat(xs, dim=0).contiguous()
    y = torch.cat(ys, dim=0).contiguous()
    return Z, y


def build_feature_cache(
    ckpt_path: Optional[Path],
    data_root: Path,
    out_path: Path,
    seed: int = 42,
    weight_bits: int = 32,
    act_bits: Optional[int] = None,
    l2_normalize: bool = True,
    batch_size: int = 512,
    num_workers: Optional[int] = None,
    device_pref: str = "auto",
    download: bool = False,
    overwrite: bool = False,
    synthetic: bool = False,
    width_mult: float = 0.35,
) -> Path:
    """Extract and atomically cache frozen MobileNetV2-Tiny features conforming to CONTRACT.md §2."""
    if out_path.exists() and not overwrite:
        print(f"[cache_features] Reusing existing cache: {out_path}", flush=True)
        return out_path

    t0 = time.time()
    set_seed(seed)
    device = get_device(device_pref)

    if synthetic:
        train_ds = SyntheticContinualDataset(num_samples_per_class=80, num_classes=10, seed=seed)
        test_ds = SyntheticContinualDataset(num_samples_per_class=30, num_classes=10, seed=seed + 999)
        num_classes = 10
        wm = width_mult
        backbone = build_backbone("mobilenetv2_tiny", num_classes=num_classes, width_mult=wm)
        ckpt_used = "synthetic_init"
    else:
        if ckpt_path is None or not ckpt_path.exists():
            raise FileNotFoundError(
                f"Backbone checkpoint not found: {ckpt_path}. "
                "Provide --ckpt pointing to a trained MobileNetV2-Tiny checkpoint or use --synthetic."
            )
        ckpt_meta = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt_meta.get("config", {}) if isinstance(ckpt_meta, dict) else {}
        wm = float(cfg.get("width_mult", width_mult))
        num_classes = 10
        backbone = build_backbone("mobilenetv2_tiny", num_classes=num_classes, width_mult=wm)
        load_ckpt_strict_backbone(backbone, ckpt_path)
        train_ds, test_ds = load_deterministic_cifar10(data_root=data_root, download=download)
        ckpt_used = str(ckpt_path)

    effective_act_bits = (
        int(act_bits) if act_bits is not None else (8 if int(weight_bits) < 32 else 32)
    )
    use_quant_wrapper = int(weight_bits) < 32 or effective_act_bits < 32
    if use_quant_wrapper:
        extractor: torch.nn.Module = QuantizedFeatureExtractor(
            backbone,
            weight_bits=int(weight_bits),
            act_bits=effective_act_bits,
            l2_normalize=bool(l2_normalize),
        ).to(device)
    else:
        extractor = backbone.to(device)
    extractor.eval()

    Z_train, y_train = _extract_split(
        extractor, train_ds, batch_size, num_workers, device, use_quant_wrapper, l2_normalize
    )
    Z_test, y_test = _extract_split(
        extractor, test_ds, batch_size, num_workers, device, use_quant_wrapper, l2_normalize
    )

    # Strict output contract assertions before atomic persistence
    assert Z_train.dtype == torch.float32 and Z_test.dtype == torch.float32
    assert y_train.dtype == torch.int64 and y_test.dtype == torch.int64
    assert Z_train.ndim == 2 and Z_test.ndim == 2 and Z_train.shape[1] == Z_test.shape[1]
    assert Z_train.shape[0] == y_train.shape[0] and Z_test.shape[0] == y_test.shape[0]
    assert int(y_train.min().item()) >= 0 and int(y_train.max().item()) < num_classes
    assert int(y_test.min().item()) >= 0 and int(y_test.max().item()) < num_classes
    assert torch.isfinite(Z_train).all(), "Non-finite values detected in Z_train"
    assert torch.isfinite(Z_test).all(), "Non-finite values detected in Z_test"

    payload = {
        "Z_train": Z_train,
        "y_train": y_train,
        "Z_test": Z_test,
        "y_test": y_test,
        "num_classes": int(num_classes),
        "seed": int(seed),
        "meta": {
            "backbone": "mobilenetv2_tiny",
            "width_mult": float(wm),
            "d0": int(Z_train.shape[1]),
            "weight_bits": int(weight_bits),
            "act_bits": int(effective_act_bits),
            "l2_normalized": bool(l2_normalize),
            "synthetic": bool(synthetic),
            "ckpt_path": ckpt_used,
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)

    tr_norm = float(Z_train.norm(p=2, dim=1).mean().item())
    te_norm = float(Z_test.norm(p=2, dim=1).mean().item())
    print(
        f"[cache_features] Saved {out_path} | Z_train={tuple(Z_train.shape)} "
        f"Z_test={tuple(Z_test.shape)} | W{weight_bits}/A{effective_act_bits} "
        f"l2={l2_normalize} (mean_norm tr={tr_norm:.4f}, te={te_norm:.4f}) | "
        f"device={device} elapsed={time.time() - t0:.2f}s",
        flush=True,
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache frozen MobileNetV2-Tiny CIFAR-10 features to local disk."
    )
    parser.add_argument("--ckpt", type=str, default=str(DEFAULT_CKPT))
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--cache-dir", type=str, default="/tmp/tiny_acl_cache")
    parser.add_argument("--out-path", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weight-bits", type=int, default=32, help="32=FP32 (default), 8=INT8 PTQ")
    parser.add_argument("--act-bits", type=int, default=None, help="Defaults to 32 (if W=32) or 8 (if W<32)")
    parser.add_argument("--no-l2-normalize", action="store_true")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--synthetic", action="store_true", help="Fast zero-download synthetic smoke mode")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_dir = Path(args.cache_dir)
    if args.out_path:
        out_path = Path(args.out_path)
    else:
        tag = "synthetic" if args.synthetic else "cifar10"
        out_path = cache_dir / f"mv2_tiny_{tag}_seed{args.seed}.pt"

    build_feature_cache(
        ckpt_path=None if args.synthetic else Path(args.ckpt),
        data_root=Path(args.data_root),
        out_path=out_path,
        seed=args.seed,
        weight_bits=args.weight_bits,
        act_bits=args.act_bits,
        l2_normalize=not args.no_l2_normalize,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_pref=args.device,
        download=args.download,
        overwrite=args.overwrite,
        synthetic=args.synthetic,
    )


if __name__ == "__main__":
    main()
