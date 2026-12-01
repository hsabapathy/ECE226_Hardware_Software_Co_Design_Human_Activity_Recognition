"""UCI HAR 561-feature data as PyTorch DataLoaders, standardized.

    from har_torch import get_dataloaders
    train_dl, val_dl, test_dl, info = get_dataloaders(batch_size=64)

Batches are (x, y): x float32 (B, 561), y int64 (B,) class indices 0..5,
which is what nn.CrossEntropyLoss expects (no one-hot needed).
Mean/std come from the training portion only (after the val split is
removed) and are applied to val and test, so nothing leaks into scaling.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

DATA_DIR = Path(__file__).resolve().parent / "data" / "UCI HAR Dataset"
ACTIVITY_LABELS = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
]


def _load_split(split: str, data_dir: Path):
    X = np.loadtxt(data_dir / split / f"X_{split}.txt", dtype=np.float32)
    y = np.loadtxt(data_dir / split / f"y_{split}.txt", dtype=np.int64) - 1  # 1..6 -> 0..5
    assert X.shape == (y.shape[0], 561)
    return X, y


def fit_pca(Z: np.ndarray, k: int, whiten: bool = True):
    """PCA on already-standardized data Z (N, D) via SVD.

    Returns components (k, D), per-component scale (k,), explained-variance
    ratio (k,). Projection is  p = (Z @ components.T) / scale ; with
    whiten=True each output has unit variance on the fitting data, which
    keeps fixed-point ranges similar across components.
    """
    Zc = Z - Z.mean(axis=0)  # ~0 already, but keep PCA exact
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    var = S ** 2 / (len(Z) - 1)
    comps = Vt[:k].astype(np.float32)
    scale = np.sqrt(var[:k]).astype(np.float32) if whiten else np.ones(k, np.float32)
    return comps, scale, (var[:k] / var.sum()).astype(np.float32)


def get_dataloaders(batch_size: int = 64, val_frac: float = 0.1, seed: int = 0,
                    data_dir: Path = DATA_DIR, eps: float = 1e-8, num_workers: int = 0,
                    pca_components: int = None, whiten: bool = True):
    """Return train_dl, val_dl (None if val_frac == 0), test_dl, info dict.

    info has 'mean', 'std' (float32 numpy, shape (561,)), 'labels',
    'num_features' and 'num_classes'.

    With pca_components=k, features are standardized then projected onto the
    top-k principal components (fit on the training portion only), so
    batches are (B, k). The whole preprocessing is then one affine map of
    the raw 561 features, stored in info as 'proj_W' (k, 561) and
    'proj_b' (k,):  x_k = proj_W @ x_raw + proj_b.
    Also in info: 'pca_components', 'pca_scale', 'explained_variance_ratio'.
    """
    X_train, y_train = _load_split("train", data_dir)
    X_test, y_test = _load_split("test", data_dir)

    # Random, seeded train/val split before computing scaling stats
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X_train))
    n_val = int(round(val_frac * len(X_train)))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
    X_val, y_val = X_train[val_idx], y_train[val_idx]

    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    info = dict(mean=mean, std=std, labels=ACTIVITY_LABELS,
                num_features=561, num_classes=len(ACTIVITY_LABELS))

    # Every preprocessing path is an affine map x -> W x + b of the raw features
    W = np.diag(1.0 / (std + eps)).astype(np.float32)
    b = (-mean / (std + eps)).astype(np.float32)
    if pca_components:
        comps, scale, evr = fit_pca((X_tr - mean) / (std + eps), pca_components, whiten)
        P = comps / scale[:, None]           # (k, 561)
        W, b = P @ W, P @ b                  # fold standardization into the projection
        info.update(num_features=pca_components, pca_components=comps, pca_scale=scale,
                    explained_variance_ratio=evr)
    info.update(proj_W=W.astype(np.float32), proj_b=b.astype(np.float32))

    def make(X, y, shuffle):
        X = (X @ info["proj_W"].T + info["proj_b"]).astype(np.float32)
        ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
        g = torch.Generator().manual_seed(seed) if shuffle else None
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                          generator=g, num_workers=num_workers)

    train_dl = make(X_tr, y_tr, shuffle=True)
    val_dl = make(X_val, y_val, shuffle=False) if n_val > 0 else None
    test_dl = make(X_test, y_test, shuffle=False)
    return train_dl, val_dl, test_dl, info


if __name__ == "__main__":
    train_dl, val_dl, test_dl, info = get_dataloaders()
    for name, dl in [("train", train_dl), ("val", val_dl), ("test", test_dl)]:
        X = dl.dataset.tensors[0]
        y = dl.dataset.tensors[1]
        print(f"{name:5s} n={len(dl.dataset):5d} batches={len(dl):4d} "
              f"X mean={X.mean():+.4f} std={X.std():.4f} "
              f"classes={torch.bincount(y, minlength=6).tolist()}")
    xb, yb = next(iter(train_dl))
    print("batch:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype,
          "label range", int(yb.min()), "-", int(yb.max()))
