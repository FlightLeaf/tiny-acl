"""E1: Lightweight Backbone Pretraining & Quantized (INT8/INT4) Evaluation (RTX 5070 Ti)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader, make_train_loader
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import fake_quantize_model_weights
from tinyacl.utils.seed import create_run_dir, get_device, set_seed


@torch.no_grad()
def evaluate_cls(model: nn.Module, loader, device: torch.device) -> float:
    model.eval()
    correct, total = 0, 0
    non_blocking = device.type == "cuda"
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=non_blocking)
        yb = yb.to(device, non_blocking=non_blocking)
        preds = model(xb).argmax(dim=1)
        correct += int((preds == yb).sum().item())
        total += int(yb.numel())
    return 100.0 * correct / max(1, total)


def train_backbone(
    model: nn.Module,
    train_loader,
    test_loader,
    epochs: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
) -> float:
    model.to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    non_blocking = device.type == "cuda"
    best_acc = 0.0
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=non_blocking)
            yb = yb.to(device, non_blocking=non_blocking)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            opt.step()
        sched.step()
        if ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            acc = evaluate_cls(model, test_loader, device)
            best_acc = max(best_acc, acc)
            print(f"  [E1 Epoch {ep:3d}/{epochs}] test_acc={acc:.2f}% (best={best_acc:.2f}%)", flush=True)
    return best_acc


def main() -> None:
    parser = argparse.ArgumentParser(description="E1: Pretrain TinyML backbone and evaluate PTQ INT8/INT4.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "e1_pretrain_cifar10.yaml"))
    parser.add_argument("--backbone", type=str, default=None, choices=["tiny_dscnn", "mobilenetv2_tiny"])
    parser.add_argument("--width-mult", type=float, default=None)
    parser.add_argument("--base-classes", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--cudnn-benchmark", action="store_true")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.backbone is not None:
        cfg["backbone"] = args.backbone
    if args.width_mult is not None:
        cfg["width_mult"] = args.width_mult
    if args.base_classes is not None:
        cfg["base_classes"] = args.base_classes
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.dataset is not None:
        cfg["dataset"] = args.dataset
    if args.device is not None:
        cfg["device"] = args.device

    device = get_device(cfg["device"])
    use_bench = bool(args.cudnn_benchmark) and (device.type == "cuda")
    set_seed(cfg["seed"], deterministic=not use_bench, cudnn_benchmark=use_bench)
    run_dir = create_run_dir(
        ROOT / cfg["results_root"],
        cfg["exp_id"],
        tag=f"{cfg['backbone']}_{cfg['dataset']}_b{cfg['base_classes']}",
    )
    print(f"[E1] Device={device} | cuDNNBenchmark={use_bench} | RunDir={run_dir}", flush=True)

    builder = ContinualStreamBuilder(
        dataset_name=cfg["dataset"],
        data_root=ROOT / cfg["data_root"],
        num_tasks=cfg["num_tasks"],
        base_classes=cfg["base_classes"],
        protocol=cfg["protocol"],
        seed=cfg["seed"],
        download=cfg.get("download", False),
    )
    base_split, _ = builder.build_base_and_incremental_splits()
    tr_ds = base_split.train_subset if base_split is not None else builder.train_ds
    te_ds = base_split.test_subset if base_split is not None else builder.test_ds

    tr_loader = make_train_loader(tr_ds, batch_size=cfg["batch_size"], num_workers=args.num_workers)
    te_loader = make_eval_loader(
        te_ds, batch_size=cfg["batch_size"], num_workers=args.num_workers, persistent_workers=True
    )

    model = build_backbone(cfg["backbone"], num_classes=builder.num_classes, width_mult=cfg["width_mult"])
    n_params = count_backbone_params(model)
    print(
        f"[E1] Backbone={cfg['backbone']} | backbone_params={n_params:,} | "
        f"INT8_flash~{n_params/1024:.1f} KB | num_workers={tr_loader.num_workers}",
        flush=True,
    )

    try:
        best_epoch_acc = train_backbone(
            model, tr_loader, te_loader,
            epochs=cfg["epochs"], lr=cfg["lr"], weight_decay=cfg["weight_decay"], device=device,
        )
    finally:
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    # Evaluate FP32, INT8, and INT4 strictly on the EXACT SAME saved final checkpoint
    fp32_acc = evaluate_cls(model, te_loader, device)
    int8_model = fake_quantize_model_weights(model, weight_bits=8).to(device)
    int4_model = fake_quantize_model_weights(model, weight_bits=4).to(device)
    int8_acc = evaluate_cls(int8_model, te_loader, device)
    int4_acc = evaluate_cls(int4_model, te_loader, device)

    ckpt_path = run_dir / "backbone_fp32.pt"
    torch.save({"state_dict": model.state_dict(), "config": cfg, "num_classes": builder.num_classes}, ckpt_path)

    summary = {
        "backbone": cfg["backbone"],
        "dataset": cfg["dataset"],
        "backbone_params": n_params,
        "best_epoch_test_acc": round(best_epoch_acc, 3),
        "fp32_acc": round(fp32_acc, 3),
        "int8_ptq_acc": round(int8_acc, 3),
        "int4_ptq_acc": round(int4_acc, 3),
        "int8_drop_pp": round(fp32_acc - int8_acc, 3),
        "int4_drop_pp": round(fp32_acc - int4_acc, 3),
        "checkpoint": str(ckpt_path),
    }
    (run_dir / "e1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[E1] Summary:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
