"""E2 Continual Learning Baselines under MCU Resource Constraints.

Includes:
  - SequentialFinetuneCL: Lower bound (sequential SGD without anti-forgetting)
  - LightEWCCL:           Lightweight diagonal-Fisher EWC restricted to trainable head
  - LightLwFCL:           Lightweight Learning-without-Forgetting (logit KD, no replay)
  - CompressedReplayCL:   LifeLearner-Lite style INT8 quantized latent-feature replay
  - SparseLastKCL:        TTE-style static sparse channel update baseline
  - OFSCILPrototypeCL:    O-FSCIL (Wibowo et al., IEEE DATE 2024) expandable quantized prototypes
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from tinyacl.models.quant_sim import asymmetric_tensor_quantize, quantize_tensor_fixed_point


class _BaseLinearCL(nn.Module):
    """Common head trainer operating on extracted frozen features."""

    def __init__(self, feat_dim: int, num_classes: int, lr: float = 1e-2, epochs: int = 15, batch_size: int = 64) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.head = nn.Linear(feat_dim, num_classes)
        self.seen_classes: List[int] = []

    def _record_classes(self, y: torch.Tensor) -> None:
        for c in torch.unique(y).tolist():
            if int(c) not in self.seen_classes:
                self.seen_classes.append(int(c))

    @torch.no_grad()
    def predict(self, feats: torch.Tensor) -> torch.Tensor:
        logits = self.head(feats)
        if self.seen_classes:
            mask = torch.ones(self.num_classes, dtype=torch.bool, device=logits.device)
            mask[self.seen_classes] = False
            logits = logits.masked_fill(mask.unsqueeze(0), -1e9)
        return logits

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        raise NotImplementedError


class SequentialFinetuneCL(_BaseLinearCL):
    """Lower bound: naive sequential SGD with zero forgetting protection."""

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        self._record_classes(labels)
        loader = DataLoader(TensorDataset(feats, labels), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                F.cross_entropy(self.head(xb), yb).backward()
                opt.step()
        self.head.eval()


class LightEWCCL(_BaseLinearCL):
    """Lightweight diagonal-Fisher EWC operating on the classification head."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        ewc_lambda: float = 50.0,
        lr: float = 1e-2,
        epochs: int = 15,
        batch_size: int = 64,
    ) -> None:
        super().__init__(feat_dim, num_classes, lr, epochs, batch_size)
        self.ewc_lambda = ewc_lambda
        self.fisher: Dict[str, torch.Tensor] = {}
        self.prev_params: Dict[str, torch.Tensor] = {}

    def _estimate_fisher(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        loader = DataLoader(TensorDataset(feats, labels), batch_size=self.batch_size, shuffle=False)
        acc = {n: torch.zeros_like(p) for n, p in self.head.named_parameters()}
        self.head.eval()
        for xb, yb in loader:
            self.head.zero_grad()
            F.cross_entropy(self.head(xb), yb).backward()
            for n, p in self.head.named_parameters():
                if p.grad is not None:
                    acc[n] += (p.grad.detach() ** 2) * xb.shape[0]
        total = max(1, feats.shape[0])
        for n, p in self.head.named_parameters():
            cur_f = acc[n] / float(total)
            self.fisher[n] = self.fisher[n] + cur_f if n in self.fisher else cur_f
            self.prev_params[n] = p.detach().clone()

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        self._record_classes(labels)
        loader = DataLoader(TensorDataset(feats, labels), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss = F.cross_entropy(self.head(xb), yb)
                if self.fisher:
                    pen = sum((self.fisher[n] * (p - self.prev_params[n]) ** 2).sum() for n, p in self.head.named_parameters())
                    loss = loss + 0.5 * self.ewc_lambda * pen
                loss.backward()
                opt.step()
        self._estimate_fisher(feats, labels)
        self.head.eval()


class LightLwFCL(_BaseLinearCL):
    """Lightweight Learning-without-Forgetting via logit knowledge distillation."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        kd_alpha: float = 1.0,
        temperature: float = 2.0,
        lr: float = 1e-2,
        epochs: int = 15,
        batch_size: int = 64,
    ) -> None:
        super().__init__(feat_dim, num_classes, lr, epochs, batch_size)
        self.kd_alpha = kd_alpha
        self.temperature = temperature
        self.old_head: Optional[nn.Linear] = None

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        prev_classes = list(self.seen_classes)
        self._record_classes(labels)
        loader = DataLoader(TensorDataset(feats, labels), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                logits = self.head(xb)
                loss = F.cross_entropy(logits, yb)
                if self.old_head is not None and prev_classes:
                    with torch.no_grad():
                        old_logits = self.old_head(xb)[:, prev_classes]
                    T = self.temperature
                    kd = F.kl_div(
                        F.log_softmax(logits[:, prev_classes] / T, dim=1),
                        F.softmax(old_logits / T, dim=1),
                        reduction="batchmean",
                    ) * (T * T)
                    loss = loss + self.kd_alpha * kd
                loss.backward()
                opt.step()
        self.old_head = copy.deepcopy(self.head).eval()
        self.head.eval()


class CompressedReplayCL(_BaseLinearCL):
    """LifeLearner-Lite style INT8 quantized latent-feature replay under strict KB buffer budget."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        buffer_kb: float = 64.0,
        replay_bits: int = 8,
        lr: float = 1e-2,
        epochs: int = 15,
        batch_size: int = 64,
    ) -> None:
        super().__init__(feat_dim, num_classes, lr, epochs, batch_size)
        bytes_per_sample = feat_dim * (replay_bits / 8.0) + 2.0
        self.max_samples = max(num_classes, int((buffer_kb * 1024.0) // bytes_per_sample))
        self.replay_bits = replay_bits
        self.buf_feats: Optional[torch.Tensor] = None
        self.buf_labels: Optional[torch.Tensor] = None

    def _update_buffer(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        q_feats = asymmetric_tensor_quantize(feats.detach(), bits=self.replay_bits)
        if self.buf_feats is None:
            all_f, all_y = q_feats, labels.detach()
        else:
            all_f = torch.cat([self.buf_feats, q_feats], dim=0)
            all_y = torch.cat([self.buf_labels, labels.detach()], dim=0)

        classes = torch.unique(all_y).tolist()
        per_cls = max(1, self.max_samples // max(1, len(classes)))
        keep_f, keep_y = [], []
        for c in classes:
            idx = torch.where(all_y == c)[0]
            if idx.numel() > per_cls:
                idx = idx[torch.randperm(idx.numel(), device=idx.device)[:per_cls]]
            keep_f.append(all_f[idx])
            keep_y.append(all_y[idx])
        self.buf_feats = torch.cat(keep_f, dim=0)
        self.buf_labels = torch.cat(keep_y, dim=0)

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        self._record_classes(labels)
        if self.buf_feats is not None:
            tr_f = torch.cat([feats, self.buf_feats.to(feats.device)], dim=0)
            tr_y = torch.cat([labels, self.buf_labels.to(labels.device)], dim=0)
        else:
            tr_f, tr_y = feats, labels
        loader = DataLoader(TensorDataset(tr_f, tr_y), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                F.cross_entropy(self.head(xb), yb).backward()
                opt.step()
        self._update_buffer(feats, labels)
        self.head.eval()


class SparseLastKCL(_BaseLinearCL):
    """TTE-style static sparse channel-subset update baseline."""

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        active_ratio: float = 0.25,
        lr: float = 1e-2,
        epochs: int = 15,
        batch_size: int = 64,
    ) -> None:
        super().__init__(feat_dim, num_classes, lr, epochs, batch_size)
        k = max(1, int(round(feat_dim * active_ratio)))
        mask = torch.zeros(1, feat_dim)
        mask[:, :k] = 1.0
        self.register_buffer("sparse_mask", mask)

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        self._record_classes(labels)
        loader = DataLoader(TensorDataset(feats, labels), batch_size=self.batch_size, shuffle=True)
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                F.cross_entropy(self.head(xb), yb).backward()
                if self.head.weight.grad is not None:
                    self.head.weight.grad.mul_(self.sparse_mask.to(self.head.weight.grad.device))
                opt.step()
        self.head.eval()


class OFSCILPrototypeCL(nn.Module):
    """O-FSCIL baseline (Wibowo et al., IEEE DATE 2024): frozen backbone + expandable quantized prototypes.

    Stores running L2-normalized class prototypes in INT8/Q15 Explicit Memory (zero covariance matrix,
    zero backpropagation, single-pass update). Closest published MCU class-incremental baseline.
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        proto_precision: str = "q7",
        temperature: float = 16.0,
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.proto_precision = proto_precision.lower()
        self.temperature = temperature
        self.register_buffer("proto_sum", torch.zeros(num_classes, feat_dim, dtype=torch.float32))
        self.register_buffer("proto_quant", torch.zeros(num_classes, feat_dim, dtype=torch.float32))
        self.register_buffer("class_counts", torch.zeros(num_classes, dtype=torch.float32))

    @torch.no_grad()
    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        f = F.normalize(feats.to(self.proto_sum.device, dtype=torch.float32), p=2, dim=1)
        y = labels.to(self.proto_sum.device, dtype=torch.long)
        for c in torch.unique(y).tolist():
            mask = y == int(c)
            self.proto_sum[int(c)] += f[mask].sum(dim=0)
            self.class_counts[int(c)] += float(mask.sum().item())
            mean_vec = F.normalize(self.proto_sum[int(c)].unsqueeze(0), p=2, dim=1).squeeze(0)
            self.proto_quant[int(c)] = quantize_tensor_fixed_point(mean_vec, precision=self.proto_precision)

    @torch.no_grad()
    def predict(self, feats: torch.Tensor) -> torch.Tensor:
        f = F.normalize(feats.to(self.proto_quant.device, dtype=torch.float32), p=2, dim=1)
        p = F.normalize(self.proto_quant, p=2, dim=1)
        logits = self.temperature * (f @ p.T)
        unseen = self.class_counts <= 0
        logits = logits.masked_fill(unseen.unsqueeze(0), -1e9)
        return logits
