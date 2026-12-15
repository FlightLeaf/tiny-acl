"""E2 Continual Learning Baselines under MCU Resource Constraints.

Includes:
  - SequentialFinetuneCL: Lower bound (sequential SGD without anti-forgetting)
  - LightEWCCL:           Lightweight diagonal-Fisher EWC restricted to trainable head
  - LightLwFCL:           Lightweight Learning-without-Forgetting (logit KD, no replay)
  - CompressedReplayCL:   LifeLearner-Lite style INT8 quantized latent-feature replay
  - SparseLastKCL:        TTE-style static sparse channel update baseline
  - OFSCILPrototypeCL:    O-FSCIL (Wibowo et al., IEEE DATE 2024) expandable quantized prototypes
  - DeepSLDACL:           Deep SLDA (Hayes & Kanan, CVPRW 2020) streaming LDA (plastic/fixed, FP32/quant)
  - FeCAMCL:              FeCAM (Goswami et al., NeurIPS 2023) Tukey + Mahalanobis covariance baseline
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


def _iter_minibatches(feats: torch.Tensor, labels: torch.Tensor, batch_size: int, shuffle: bool = True):
    """Fast GPU-resident minibatch slicer (avoids Python TensorDataset per-sample collation overhead)."""
    n = feats.shape[0]
    if shuffle:
        perm = torch.randperm(n, device=feats.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            yield feats[idx], labels[idx]
    else:
        for i in range(0, n, batch_size):
            yield feats[i : i + batch_size], labels[i : i + batch_size]


class SequentialFinetuneCL(_BaseLinearCL):
    """Lower bound: naive sequential SGD with zero forgetting protection."""

    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        self._record_classes(labels)
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in _iter_minibatches(feats, labels, self.batch_size, shuffle=True):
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
        acc = {n: torch.zeros_like(p) for n, p in self.head.named_parameters()}
        self.head.eval()
        for xb, yb in _iter_minibatches(feats, labels, self.batch_size, shuffle=False):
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
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in _iter_minibatches(feats, labels, self.batch_size, shuffle=True):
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
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in _iter_minibatches(feats, labels, self.batch_size, shuffle=True):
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
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, momentum=0.9, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in _iter_minibatches(tr_f, tr_y, self.batch_size, shuffle=True):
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
        opt = torch.optim.SGD(self.head.parameters(), lr=self.lr, weight_decay=1e-4)
        self.head.train()
        for _ in range(self.epochs):
            for xb, yb in _iter_minibatches(feats, labels, self.batch_size, shuffle=True):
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


class DeepSLDACL(nn.Module):
    """Deep SLDA (Hayes & Kanan, CVPRW 2020): Streaming Linear Discriminant Analysis.

    Supports:
      - `plastic=True`:  online running within-class covariance update (Hayes & Kanan Eq. 2-3)
      - `plastic=False`: fixed covariance estimated on the first task/base session only
      - `cov_precision`: `'fp32'` (original paper) or fixed-point `'q15'`/`'q10'`/`'q7_global'`
      - `proto_precision`: `'fp32'` (original paper) or `'q7'`/`'q15'`
      - `shrinkage`: fixed scalar shrinkage (paper default `1e-4`: `(1 - eps) * Sigma + eps * I`)
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        shrinkage: float = 1e-4,
        plastic: bool = True,
        cov_precision: str = "fp32",
        proto_precision: str = "fp32",
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.shrinkage = float(shrinkage)
        self.plastic = bool(plastic)
        self.cov_precision = cov_precision.lower()
        self.proto_precision = proto_precision.lower()
        self.register_buffer("mu_k", torch.zeros(num_classes, feat_dim, dtype=torch.float32))
        self.register_buffer("c_k", torch.zeros(num_classes, dtype=torch.float32))
        self.register_buffer("sigma", torch.zeros(feat_dim, feat_dim, dtype=torch.float32))
        self.num_updates: int = 0
        self.cov_frozen: bool = False
        self.init_chol_failures: int = 0
        self.total_solves: int = 0
        self._W: Optional[torch.Tensor] = None
        self._b: Optional[torch.Tensor] = None

    @torch.no_grad()
    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        dev = self.mu_k.device
        x = feats.to(dev, dtype=torch.float32)
        y = labels.to(dev, dtype=torch.long)
        D = self.feat_dim

        # Exact batch-equivalent Chan/Welford update of running mean & within-class covariance
        # (matches Hayes & Kanan plastic online covariance while running in O(N*D^2) vectorized ops)
        if not self.cov_frozen:
            S_prev = self.sigma * float(self.num_updates)
            delta_S = torch.zeros(D, D, device=dev, dtype=torch.float32)
            for c in torch.unique(y).tolist():
                c_i = int(c)
                xc = x[y == c_i]
                m_c = float(xc.shape[0])
                mean_b = xc.mean(dim=0)
                xc_cent = xc - mean_b.unsqueeze(0)
                delta_S = delta_S + xc_cent.T @ xc_cent
                n_old = float(self.c_k[c_i].item())
                if n_old > 0.0:
                    diff = mean_b - self.mu_k[c_i]
                    delta_S = delta_S + (n_old * m_c / (n_old + m_c)) * torch.outer(diff, diff)
            new_total = self.num_updates + int(x.shape[0])
            sigma_new = (S_prev + delta_S) / float(max(new_total, 1))
            if self.cov_precision != "fp32":
                sigma_new = quantize_tensor_fixed_point(sigma_new, precision=self.cov_precision)
            self.sigma.copy_(0.5 * (sigma_new + sigma_new.T))
            self.num_updates = new_total
            if not self.plastic:
                self.cov_frozen = True

        # Update class running means
        for c in torch.unique(y).tolist():
            c_i = int(c)
            xc = x[y == c_i]
            m_c = float(xc.shape[0])
            n_old = float(self.c_k[c_i].item())
            new_mu = (self.mu_k[c_i] * n_old + xc.sum(dim=0)) / (n_old + m_c)
            if self.proto_precision != "fp32":
                new_mu = quantize_tensor_fixed_point(new_mu, precision=self.proto_precision)
            self.mu_k[c_i] = new_mu
            self.c_k[c_i] = n_old + m_c

        self._solve_head()

    @torch.no_grad()
    def _solve_head(self) -> None:
        dev = self.sigma.device
        D = self.feat_dim
        eye = torch.eye(D, device=dev, dtype=torch.float32)
        eps = self.shrinkage
        reg = (1.0 - eps) * self.sigma + eps * eye
        reg = 0.5 * (reg + reg.T)

        self.total_solves += 1
        L = None
        try:
            L = torch.linalg.cholesky(reg)
        except RuntimeError:
            self.init_chol_failures += 1
            jitter = max(1e-5, eps * 0.5)
            for _ in range(8):
                try:
                    L = torch.linalg.cholesky(reg + jitter * eye)
                    break
                except RuntimeError:
                    jitter *= 4.0

        rhs = self.mu_k.T  # [D, K]
        if L is not None:
            W = torch.cholesky_solve(rhs, L)
        else:
            W = torch.linalg.pinv(reg) @ rhs
        self._W = W  # [D, K]
        self._b = -0.5 * (rhs * W).sum(dim=0)  # [K]

    @torch.no_grad()
    def predict(self, feats: torch.Tensor) -> torch.Tensor:
        x = feats.to(self.mu_k.device, dtype=torch.float32)
        logits = x @ self._W + self._b.unsqueeze(0)
        unseen = self.c_k <= 0
        return logits.masked_fill(unseen.unsqueeze(0), -1e9)


class FeCAMCL(nn.Module):
    """FeCAM (Goswami et al., NeurIPS 2023): Tukey transform + shrunk correlation-normalized Mahalanobis.

    Supports:
      - `per_class_cov=False` (`FeCAM-Shared`): MCU-comparable single shared covariance matrix.
      - `per_class_cov=True`  (`FeCAM-Full`):   Original paper per-class covariance reference
        (requires K * D*(D+1)/2 * 4 B -> ~7.4 MB for K=100, D=192: ~30x OOM on 256 KB MCU).
    """

    def __init__(
        self,
        feat_dim: int,
        num_classes: int,
        tukey_beta: float = 0.5,
        gamma1: float = 1.0,
        gamma2: float = 1.0,
        per_class_cov: bool = False,
        cov_precision: str = "fp32",
        proto_precision: str = "fp32",
    ) -> None:
        super().__init__()
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.tukey_beta = float(tukey_beta)
        self.gamma1 = float(gamma1)
        self.gamma2 = float(gamma2)
        self.per_class_cov = bool(per_class_cov)
        self.cov_precision = cov_precision.lower()
        self.proto_precision = proto_precision.lower()
        self.register_buffer("mu_k", torch.zeros(num_classes, feat_dim, dtype=torch.float32))
        self.register_buffer("c_k", torch.zeros(num_classes, dtype=torch.float32))
        self.register_buffer("shared_S", torch.zeros(feat_dim, feat_dim, dtype=torch.float32))
        self.n_total: int = 0
        self.cls_S: Dict[int, torch.Tensor] = {}
        self.cls_prec: Dict[int, torch.Tensor] = {}
        self.shared_prec: Optional[torch.Tensor] = None
        self._W: Optional[torch.Tensor] = None
        self._b: Optional[torch.Tensor] = None
        self.init_chol_failures: int = 0
        self.total_solves: int = 0

    def _tukey(self, x: torch.Tensor) -> torch.Tensor:
        if abs(self.tukey_beta - 1.0) < 1e-6:
            return x
        # Safe signed Tukey power transform followed by L2 norm (non-negative ReLU features keep exact x^beta)
        y = torch.sign(x) * torch.pow(x.abs().clamp(min=1e-12), self.tukey_beta)
        return F.normalize(y, p=2, dim=1)

    @staticmethod
    def _shrink_and_norm_cov(cov: torch.Tensor, gamma1: float, gamma2: float) -> torch.Tensor:
        """Goswami et al. (NeurIPS 2023) Eq. 3-5: covariance shrinkage + correlation normalization."""
        D = cov.shape[0]
        dev = cov.device
        eye = torch.eye(D, device=dev, dtype=torch.float32)
        diag = torch.diag(cov)
        v1 = diag.mean().clamp(min=1e-8)
        off_mask = ~eye.bool()
        v2 = cov[off_mask].mean() if D > 1 else torch.tensor(0.0, device=dev)
        shrunk = cov + gamma1 * v1 * eye + gamma2 * v2 * (1.0 - eye)
        # Correlation normalization
        std = torch.diag(shrunk).clamp(min=1e-8).sqrt()
        corr = shrunk / torch.outer(std, std).clamp(min=1e-8)
        corr = 0.5 * (corr + corr.T)
        # Ensure strict PD for inversion
        return corr + 1e-4 * eye

    @torch.no_grad()
    def fit_task(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        dev = self.mu_k.device
        x = self._tukey(feats.to(dev, dtype=torch.float32))
        y = labels.to(dev, dtype=torch.long)
        D = self.feat_dim

        for c in torch.unique(y).tolist():
            c_i = int(c)
            xc = x[y == c_i]
            m_c = float(xc.shape[0])
            mean_b = xc.mean(dim=0)
            xc_cent = xc - mean_b.unsqueeze(0)
            delta_c = xc_cent.T @ xc_cent
            n_old = float(self.c_k[c_i].item())
            if n_old > 0.0:
                diff = mean_b - self.mu_k[c_i]
                delta_c = delta_c + (n_old * m_c / (n_old + m_c)) * torch.outer(diff, diff)

            new_mu = (self.mu_k[c_i] * n_old + xc.sum(dim=0)) / (n_old + m_c)
            if self.proto_precision != "fp32":
                new_mu = quantize_tensor_fixed_point(new_mu, precision=self.proto_precision)
            self.mu_k[c_i] = new_mu
            self.c_k[c_i] = n_old + m_c
            self.shared_S = self.shared_S + delta_c
            if self.per_class_cov:
                prev = self.cls_S.get(c_i, torch.zeros(D, D, device=dev, dtype=torch.float32))
                self.cls_S[c_i] = prev + delta_c

        if (not self.per_class_cov) and self.cov_precision != "fp32":
            q_s = quantize_tensor_fixed_point(self.shared_S, precision=self.cov_precision)
            self.shared_S.copy_(0.5 * (q_s + q_s.T))

        self.n_total += int(x.shape[0])

        # Invert / Cholesky-solve shrunk normalized covariance(s)
        if self.per_class_cov:
            self.cls_prec.clear()
            for c_i, S_c in self.cls_S.items():
                cov_c = S_c / max(float(self.c_k[c_i].item()) - 1.0, 1.0)
                reg_c = self._shrink_and_norm_cov(cov_c, self.gamma1, self.gamma2)
                self.cls_prec[c_i] = torch.linalg.pinv(reg_c)
        elif self.cov_precision != "fp32":
            # MCU-feasible quantized shared FeCAM: Cholesky-solve W directly (no resident shared_prec!)
            cov_s = self.shared_S / max(float(self.n_total) - 1.0, 1.0)
            reg_s = self._shrink_and_norm_cov(cov_s, self.gamma1, self.gamma2)
            eye = torch.eye(D, device=dev, dtype=torch.float32)
            self.total_solves += 1
            L = None
            try:
                L = torch.linalg.cholesky(reg_s)
            except RuntimeError:
                self.init_chol_failures += 1
                jitter = 1e-4
                for _ in range(8):
                    try:
                        L = torch.linalg.cholesky(reg_s + jitter * eye)
                        break
                    except RuntimeError:
                        jitter *= 4.0
            rhs = self.mu_k.T  # [D, K]
            PW = torch.cholesky_solve(rhs, L) if L is not None else (torch.linalg.pinv(reg_s) @ rhs)
            self._W = 2.0 * PW
            self._b = -(rhs * PW).sum(dim=0)
            self.shared_prec = None
        else:
            cov_s = self.shared_S / max(float(self.n_total) - 1.0, 1.0)
            reg_s = self._shrink_and_norm_cov(cov_s, self.gamma1, self.gamma2)
            self.shared_prec = torch.linalg.pinv(reg_s)
            self._W = None
            self._b = None

    @torch.no_grad()
    def predict(self, feats: torch.Tensor) -> torch.Tensor:
        dev = self.mu_k.device
        x = self._tukey(feats.to(dev, dtype=torch.float32))
        N = x.shape[0]
        logits = torch.full((N, self.num_classes), -1e9, device=dev, dtype=torch.float32)

        seen_ids = torch.where(self.c_k > 0)[0].tolist()
        if not self.per_class_cov:
            if self._W is not None and self._b is not None:
                logits = x @ self._W + self._b.unsqueeze(0)
            else:
                P = self.shared_prec
                # Equivalent to -(x - mu_c)^T P (x - mu_c) up to class-independent x^T P x
                PW = P @ self.mu_k.T  # [D, K]
                quad = (self.mu_k.T * PW).sum(dim=0)  # [K]
                logits = 2.0 * (x @ PW) - quad.unsqueeze(0)
            unseen = self.c_k <= 0
            logits = logits.masked_fill(unseen.unsqueeze(0), -1e9)
        else:
            for c_i in seen_ids:
                P = self.cls_prec[c_i]
                diff = x - self.mu_k[c_i].unsqueeze(0)
                dist = (diff @ P * diff).sum(dim=1)
                logits[:, c_i] = -dist
        return logits
