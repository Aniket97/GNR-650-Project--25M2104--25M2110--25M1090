"""Simple batching iterator + train/val split + data-scale subsampling
helpers (the subsampling utilities are used by the Core Component 3 data-
scaling experiments, not needed for a plain train/test run)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np


class DataLoader:
    """Batching iterator over a dataset.

    ``num_workers > 0`` decodes the items of each batch on a thread pool.
    ``ImageFolderDataset.__getitem__`` spends its time in Pillow's C
    decode + resize, which releases the GIL, so this gives a near-linear
    speedup for the (otherwise single-threaded, Lustre-bound) image load
    that dominates ``test.py``'s wall time. It is a no-op once the dataset
    is serving from its in-RAM cache (``cache=True``), so passing it in
    training is harmless.
    """

    def __init__(self, dataset, batch_size=32, shuffle=True, seed=0, indices=None,
                 drop_last=False, num_workers=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = list(range(len(dataset))) if indices is None else list(indices)
        self.drop_last = drop_last
        self.num_workers = int(num_workers)
        self._pool = (
            ThreadPoolExecutor(max_workers=self.num_workers)
            if self.num_workers > 0 else None
        )
        self.rng = np.random.RandomState(seed)

    def __iter__(self):
        idx = self.indices.copy()
        if self.shuffle:
            self.rng.shuffle(idx)

        n = len(idx)
        step = self.batch_size
        limit = (n // step) * step if self.drop_last else n

        for i in range(0, limit, step):
            batch_idx = idx[i:i + step]
            if self._pool is not None:
                items = list(self._pool.map(self.dataset.__getitem__, batch_idx))
            else:
                items = [self.dataset[j] for j in batch_idx]
            imgs, labels = zip(*items)
            yield np.stack(imgs), np.array(labels, dtype=np.int64)

    def __len__(self):
        n = len(self.indices)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size


def stratified_split(labels, val_fraction=0.1, seed=0):
    """Returns (train_indices, val_indices), stratified per class so the
    validation split has roughly the same class balance as the full set."""
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        c_idx = np.where(labels == c)[0]
        rng.shuffle(c_idx)
        n_val = max(1, int(round(len(c_idx) * val_fraction))) if len(c_idx) > 1 else 0
        val_idx.extend(c_idx[:n_val].tolist())
        train_idx.extend(c_idx[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def subsample_uniform(indices, labels, fraction, seed=0):
    """Stratified random subsample of `fraction` of the given indices,
    preserving class balance (used for the Core Component 3 data-scaling
    sweep, e.g. fraction in {0.1, 0.25, 0.5, 1.0})."""
    rng = np.random.RandomState(seed)
    indices = np.asarray(indices)
    sub_labels = labels[indices]
    keep = []
    for c in np.unique(sub_labels):
        c_idx = indices[sub_labels == c]
        rng.shuffle(c_idx)
        n_keep = max(1, int(round(len(c_idx) * fraction)))
        keep.extend(c_idx[:n_keep].tolist())
    rng.shuffle(keep)
    return keep


def subsample_nonuniform(indices, labels, fraction, seed=0):
    """Non-stratified (class-imbalanced) random subsample: draws a plain
    random `fraction` of the pooled indices without regard to class, so the
    resulting class distribution can drift from the original -- used to
    contrast against `subsample_uniform` in the data-scaling experiment."""
    rng = np.random.RandomState(seed)
    indices = np.asarray(indices).copy()
    rng.shuffle(indices)
    n_keep = max(1, int(round(len(indices) * fraction)))
    return indices[:n_keep].tolist()
