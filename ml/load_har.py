"""Load UCI HAR raw inertial signals into (N, 128, 9) train/test arrays.

Usage:
    python load_har.py            # builds arrays and saves data/har_raw.npz
    from load_har import load_har # in other code
"""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data" / "UCI HAR Dataset"

# Fixed channel order: body acc (x,y,z), body gyro (x,y,z), total acc (x,y,z)
SIGNALS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z",
    "total_acc_x", "total_acc_y", "total_acc_z",
]

ACTIVITY_LABELS = [
    "WALKING", "WALKING_UPSTAIRS", "WALKING_DOWNSTAIRS",
    "SITTING", "STANDING", "LAYING",
]


def _load_split(split: str, data_dir: Path):
    split_dir = data_dir / split
    sig_dir = split_dir / "Inertial Signals"
    # Each file: N rows x 128 samples -> stack to (N, 128, 9)
    channels = [np.loadtxt(sig_dir / f"{s}_{split}.txt", dtype=np.float32) for s in SIGNALS]
    X = np.stack(channels, axis=-1)
    # Labels are 1..6 in the files; shift to 0..5
    y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64)
    assert X.shape[0] == y.shape[0] == subjects.shape[0]
    assert X.shape[1:] == (128, len(SIGNALS))
    return X, y, subjects


def load_har(data_dir: Path = DATA_DIR):
    """Return X_train, y_train, s_train, X_test, y_test, s_test.

    X_*: float32 (N, 128, 9)  -- time-major, channels last (see SIGNALS)
    y_*: int64 (N,) in 0..5   -- see ACTIVITY_LABELS
    s_*: int64 (N,)           -- subject IDs (1..30)
    """
    X_train, y_train, s_train = _load_split("train", data_dir)
    X_test, y_test, s_test = _load_split("test", data_dir)
    return X_train, y_train, s_train, X_test, y_test, s_test


def load_har_features(data_dir: Path = DATA_DIR, num_classes: int = 6, eps: float = 1e-8):
    """Load the 561-feature version, standardized, with one-hot labels.

    Mean/std are computed on the training set only and applied to both splits.
    Returns X_train, Y_train, X_test, Y_test, (mean, std):
      X_*: float32 (N, 561), Y_*: float32 (N, 6) one-hot.
    """
    X_train = np.loadtxt(data_dir / "train" / "X_train.txt", dtype=np.float32)
    X_test = np.loadtxt(data_dir / "test" / "X_test.txt", dtype=np.float32)
    y_train = np.loadtxt(data_dir / "train" / "y_train.txt", dtype=np.int64) - 1  # 1..6 -> 0..5
    y_test = np.loadtxt(data_dir / "test" / "y_test.txt", dtype=np.int64) - 1
    assert X_train.shape[1] == X_test.shape[1] == 561

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / (std + eps)
    X_test = (X_test - mean) / (std + eps)

    eye = np.eye(num_classes, dtype=np.float32)
    return X_train, eye[y_train], X_test, eye[y_test], (mean, std)


def _main_features():
    X_train, Y_train, X_test, Y_test, (mean, std) = load_har_features()
    print(f"X_train {X_train.shape} {X_train.dtype}  Y_train {Y_train.shape}")
    print(f"X_test  {X_test.shape} {X_test.dtype}  Y_test  {Y_test.shape}")
    print(f"train mean/std after scaling: {X_train.mean():.2e} / {X_train.std():.4f}")
    print(f"test  mean/std after scaling: {X_test.mean():.4f} / {X_test.std():.4f}")
    print("one-hot rows sum to 1:", bool((Y_train.sum(1) == 1).all() and (Y_test.sum(1) == 1).all()))
    print("train class counts:", Y_train.sum(0).astype(int))
    print("test  class counts:", Y_test.sum(0).astype(int))
    out = DATA_DIR.parent / "har_features.npz"
    np.savez_compressed(out, X_train=X_train, Y_train=Y_train, X_test=X_test, Y_test=Y_test,
                        mean=mean, std=std, labels=np.array(ACTIVITY_LABELS))
    print("saved", out)


if __name__ == "__main__" and len(__import__("sys").argv) > 1 and __import__("sys").argv[1] == "features":
    _main_features()
elif __name__ == "__main__":
    X_train, y_train, s_train, X_test, y_test, s_test = load_har()
    print(f"X_train {X_train.shape} {X_train.dtype}  y_train {y_train.shape}")
    print(f"X_test  {X_test.shape} {X_test.dtype}  y_test  {y_test.shape}")
    print("train class counts:", np.bincount(y_train))
    print("test  class counts:", np.bincount(y_test))
    print("train subjects:", np.unique(s_train).size, " test subjects:", np.unique(s_test).size)
    out = DATA_DIR.parent / "har_raw.npz"
    np.savez_compressed(out, X_train=X_train, y_train=y_train, s_train=s_train,
                        X_test=X_test, y_test=y_test, s_test=s_test,
                        signals=np.array(SIGNALS), labels=np.array(ACTIVITY_LABELS))
    print("saved", out)
