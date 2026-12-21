"""Continual learning data streams: CIFAR-10, CIFAR-100, and Synthetic benchmarks.

Natively supports the existing `./base-session/dataset/cifar-10-python.tar.gz` archive
as well as both standard disjoint Class-Incremental Learning (CIL) and Si-Blurry GCIL.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
import torchvision
import torchvision.transforms as T


@dataclass
class TaskSplit:
    """Train/test subsets and class metadata for a single incremental task."""

    task_id: int
    classes: List[int]
    train_subset: Dataset
    test_subset: Dataset


class SyntheticContinualDataset(Dataset):
    """Fast deterministic Gaussian-cluster dataset for zero-download smoke tests."""

    def __init__(
        self,
        num_samples_per_class: int = 120,
        num_classes: int = 10,
        image_size: int = 32,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        centers = rng.normal(0.0, 1.8, size=(num_classes, 3, 4, 4)).astype(np.float32)
        xs: List[np.ndarray] = []
        ys: List[int] = []
        for c in range(num_classes):
            base = np.repeat(np.repeat(centers[c], image_size // 4, axis=1), image_size // 4, axis=2)
            noise = rng.normal(0.0, 0.7, size=(num_samples_per_class, 3, image_size, image_size)).astype(np.float32)
            xs.append(base[None, ...] + noise)
            ys.extend([c] * num_samples_per_class)
        self.data = torch.from_numpy(np.concatenate(xs, axis=0))
        self.targets = ys

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        return self.data[idx], self.targets[idx]


class ContinualStreamBuilder:
    """Construct base-session and incremental continual learning task sequences."""

    def __init__(
        self,
        dataset_name: str = "cifar10",
        data_root: str | Path = "./base-session/dataset",
        num_tasks: int = 5,
        base_classes: int = 0,
        protocol: str = "cil",
        ordering_mode: str = "random",
        blurry_ratio: float = 0.3,
        seed: int = 42,
        download: bool = True,
    ) -> None:
        self.dataset_name = dataset_name.lower()
        self.data_root = Path(data_root)
        self.num_tasks = num_tasks
        self.base_classes = base_classes
        self.protocol = protocol.lower()
        self.ordering_mode = ordering_mode.lower()
        self.blurry_ratio = blurry_ratio
        self.seed = seed
        self.download = download

        self.train_ds, self.test_ds, self.num_classes = self._load_datasets()
        self.class_order = self._make_class_order()

    def _load_datasets(self) -> Tuple[Dataset, Dataset, int]:
        if self.dataset_name == "synthetic":
            tr = SyntheticContinualDataset(num_samples_per_class=80, num_classes=10, seed=self.seed)
            te = SyntheticContinualDataset(num_samples_per_class=30, num_classes=10, seed=self.seed + 999)
            return tr, te, 10

        self.data_root.mkdir(parents=True, exist_ok=True)
        if self.dataset_name == "cifar10":
            mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
            tr_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
            te_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
            tr = torchvision.datasets.CIFAR10(root=str(self.data_root), train=True, download=self.download, transform=tr_tf)
            te = torchvision.datasets.CIFAR10(root=str(self.data_root), train=False, download=self.download, transform=te_tf)
            return tr, te, 10

        if self.dataset_name == "cifar100":
            mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
            tr_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(mean, std)])
            te_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
            tr = torchvision.datasets.CIFAR100(root=str(self.data_root), train=True, download=self.download, transform=tr_tf)
            te = torchvision.datasets.CIFAR100(root=str(self.data_root), train=False, download=self.download, transform=te_tf)
            return tr, te, 100

        raise ValueError(f"Unsupported dataset: {self.dataset_name}. Use cifar10, cifar100, or synthetic.")

    def _make_class_order(self) -> List[int]:
        """Construct class order supporting random as well as fixed easy/medium/hard semantic schedules.

        - 'easy':   interleaves semantically distant superclasses across tasks (lowest confusion)
        - 'medium': canonical fixed deterministic interleaved shuffle
        - 'hard':   groups visually/semantically similar classes (e.g., CIFAR-10 vehicles vs. animals;
                    CIFAR-100 coarse-superclass blocks) across adjacent tasks to maximize interference
        - 'random': seed-dependent uniform permutation
        """
        if self.ordering_mode == "hard":
            if self.dataset_name == "cifar10":
                # Vehicles (0,1,8,9) interleaved tightly with look-alike animals (2,3,4,5,6,7)
                return [0, 8, 1, 9, 3, 5, 4, 7, 2, 6]
            # For CIFAR-100 / Synthetic: contiguous index order (groups adjacent fine classes)
            return list(range(self.num_classes))
        if self.ordering_mode == "easy":
            if self.dataset_name == "cifar10":
                # Maximum cross-category separation per task
                return [0, 3, 1, 4, 8, 2, 9, 5, 6, 7]
            # Stride interleaving across superclasses
            stride = max(2, self.num_classes // max(1, self.num_tasks))
            order: List[int] = []
            for offset in range(stride):
                order.extend(range(offset, self.num_classes, stride))
            return order[: self.num_classes]
        if self.ordering_mode == "medium":
            rng = np.random.default_rng(2026)  # fixed canonical medium order
            order_arr = np.arange(self.num_classes)
            rng.shuffle(order_arr)
            return order_arr.tolist()
        rng = np.random.default_rng(self.seed)
        order_arr = np.arange(self.num_classes)
        rng.shuffle(order_arr)
        return order_arr.tolist()

    def _indices_by_class(self, ds: Dataset) -> Dict[int, List[int]]:
        targets = getattr(ds, "targets", None)
        if targets is None:
            targets = [int(ds[i][1]) for i in range(len(ds))]
        by_cls: Dict[int, List[int]] = {c: [] for c in range(self.num_classes)}
        for idx, y in enumerate(targets):
            by_cls[int(y)].append(idx)
        return by_cls

    def build_base_and_incremental_splits(self) -> Tuple[Optional[TaskSplit], List[TaskSplit]]:
        """Return (base_split_or_None, incremental_task_splits)."""
        tr_by_cls = self._indices_by_class(self.train_ds)
        te_by_cls = self._indices_by_class(self.test_ds)

        base_split: Optional[TaskSplit] = None
        offset = 0
        if self.base_classes > 0:
            base_cls = self.class_order[: self.base_classes]
            tr_idx = [i for c in base_cls for i in tr_by_cls[c]]
            te_idx = [i for c in base_cls for i in te_by_cls[c]]
            base_split = TaskSplit(
                task_id=-1,
                classes=base_cls,
                train_subset=Subset(self.train_ds, tr_idx),
                test_subset=Subset(self.test_ds, te_idx),
            )
            offset = self.base_classes

        rem_classes = self.class_order[offset:]
        assert len(rem_classes) >= self.num_tasks, "Not enough remaining classes for requested num_tasks"
        chunks = [c.tolist() for c in np.array_split(rem_classes, self.num_tasks)]

        if self.protocol == "cil":
            splits: List[TaskSplit] = []
            for t, cls_list in enumerate(chunks):
                tr_idx = [i for c in cls_list for i in tr_by_cls[c]]
                te_idx = [i for c in cls_list for i in te_by_cls[c]]
                splits.append(TaskSplit(t, cls_list, Subset(self.train_ds, tr_idx), Subset(self.test_ds, te_idx)))
            return base_split, splits

        if self.protocol == "si_blurry":
            # Si-Blurry GCIL: each class keeps (1 - blurry_ratio) in its primary task
            # and scatters blurry_ratio across all tasks to simulate overlapping non-stationary streams.
            rng = np.random.default_rng(self.seed + 101)
            task_tr_indices: List[List[int]] = [[] for _ in range(self.num_tasks)]
            for t, cls_list in enumerate(chunks):
                for c in cls_list:
                    idxs = np.array(tr_by_cls[c])
                    rng.shuffle(idxs)
                    n_blur = int(len(idxs) * self.blurry_ratio)
                    task_tr_indices[t].extend(idxs[n_blur:].tolist())
                    for idx in idxs[:n_blur]:
                        dst_t = int(rng.integers(0, self.num_tasks))
                        task_tr_indices[dst_t].append(int(idx))

            splits = []
            for t, cls_list in enumerate(chunks):
                te_idx = [i for c in cls_list for i in te_by_cls[c]]
                splits.append(TaskSplit(t, cls_list, Subset(self.train_ds, task_tr_indices[t]), Subset(self.test_ds, te_idx)))
            return base_split, splits

        raise ValueError(f"Unsupported protocol: {self.protocol}. Use 'cil' or 'si_blurry'.")


def _is_in_memory_tensor_dataset(dataset: Dataset) -> bool:
    """Return True if `dataset` (unwrapping nested `Subset`s) is already an in-memory tensor dataset."""
    cur: Dataset = dataset
    while isinstance(cur, Subset):
        cur = cur.dataset
    return isinstance(cur, (TensorDataset, SyntheticContinualDataset))


def _seed_worker(worker_id: int) -> None:
    """Deterministically seed NumPy & Python RNGs inside DataLoader worker subprocesses."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_num_workers(
    dataset: Dataset,
    num_workers: Optional[int] = None,
    *,
    for_training: bool = True,
) -> int:
    """Select a safe, high-throughput DataLoader worker count across Linux/Colab and Windows.

    - Explicit `num_workers` (int) or `TINYACL_NUM_WORKERS` env var is always respected.
    - CPU-only runs, in-memory tensor datasets, and tiny datasets (<2,048 samples) stay at `0`.
    - POSIX (Linux/Colab/AutoDL, fast CoW `fork`) defaults to `min(4, cpu_count)` when
      `cpu_count >= 2` (yielding 2 on 2-vCPU Colab T4, 4 on Colab L4 / 4+ vCPU hosts).
    - Windows (`spawn` pickles CIFAR's ~150 MB array per worker, ~15-35s startup) defaults to `0`
      so local verification/smoke scripts never stall or fail outside `__main__`.
    """
    del for_training
    if num_workers is not None:
        return max(0, int(num_workers))
    env_val = os.environ.get("TINYACL_NUM_WORKERS", "").strip()
    if env_val != "":
        return max(0, int(env_val))
    if not torch.cuda.is_available():
        return 0
    if os.name == "nt":
        return 0
    if _is_in_memory_tensor_dataset(dataset):
        return 0
    try:
        if len(dataset) < 2048:
            return 0
    except TypeError:
        pass
    cpu_cnt = os.cpu_count() or 1
    if cpu_cnt <= 1:
        return 0
    return min(4, cpu_cnt)


def make_eval_loader(
    dataset: Dataset,
    batch_size: int = 128,
    num_workers: Optional[int] = None,
    persistent_workers: bool = False,
) -> DataLoader:
    nw = resolve_num_workers(dataset, num_workers, for_training=False)
    kwargs: Dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": nw,
        "pin_memory": torch.cuda.is_available(),
    }
    if nw > 0:
        kwargs["persistent_workers"] = bool(persistent_workers)
        kwargs["worker_init_fn"] = _seed_worker
    return DataLoader(dataset, **kwargs)


def make_train_loader(
    dataset: Dataset,
    batch_size: int = 128,
    num_workers: Optional[int] = None,
    persistent_workers: Optional[bool] = None,
) -> DataLoader:
    nw = resolve_num_workers(dataset, num_workers, for_training=True)
    persist = (nw > 0) if persistent_workers is None else (bool(persistent_workers) and nw > 0)
    kwargs: Dict[str, object] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": nw,
        "pin_memory": torch.cuda.is_available(),
    }
    if nw > 0:
        kwargs["persistent_workers"] = persist
        kwargs["worker_init_fn"] = _seed_worker
    return DataLoader(dataset, **kwargs)


def load_deterministic_cifar10(
    data_root: str | Path = "./base-session/dataset",
    download: bool = False,
) -> Tuple[Dataset, Dataset]:
    """Load CIFAR-10 train/test with deterministic eval transforms (no random augmentation).

    Uses the canonical CIFAR-10 normalization statistics matching `ContinualStreamBuilder`
    so frozen-backbone feature caches are strictly reproducible across runs.
    """
    root = Path(data_root)
    if download:
        root.mkdir(parents=True, exist_ok=True)
    mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
    eval_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train_ds = torchvision.datasets.CIFAR10(
        root=str(root), train=True, download=download, transform=eval_tf
    )
    test_ds = torchvision.datasets.CIFAR10(
        root=str(root), train=False, download=download, transform=eval_tf
    )
    return train_ds, test_ds
