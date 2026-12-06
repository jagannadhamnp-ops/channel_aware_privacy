import os
import numpy as np

# Resolve paths automatically regardless of whether you run from root or src/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "Data", "UCI HAR Dataset")
OUT_DIR = os.path.join(BASE_DIR, "Data", "Processed")

# The 6 primary inertial channels specified in the project PDF
CHANNELS = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


def load_partition(split_name: str):
    """Loads the 6 inertial channels (N, 6, 128), 0-indexed activity labels, and subject IDs."""
    signals_dir = os.path.join(RAW_DIR, split_name, "Inertial Signals")
    channel_arrays = []

    for ch in CHANNELS:
        file_path = os.path.join(signals_dir, f"{ch}_{split_name}.txt")
        # Each row has 128 whitespace-separated readings
        data = np.loadtxt(file_path, dtype=np.float32)
        channel_arrays.append(data)

    # Stack along axis=1 -> shape: (num_windows, 6, 128)
    X = np.stack(channel_arrays, axis=1)

    # Labels are 1..6 in file -> convert to 0..5 for PyTorch/Scikit-learn
    y_act = np.loadtxt(os.path.join(RAW_DIR, split_name, f"y_{split_name}.txt"), dtype=np.int64) - 1

    # Subject IDs are 1..30 in file -> convert to 0..29
    y_id = np.loadtxt(os.path.join(RAW_DIR, split_name, f"subject_{split_name}.txt"), dtype=np.int64) - 1

    return X, y_act, y_id


def normalize_channels(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray):
    """Standardizes each of the 6 channels using ONLY training set statistics."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8

    return (
        (X_train - mean) / std,
        (X_val - mean) / std,
        (X_test - mean) / std,
        mean.squeeze(),
        std.squeeze(),
    )


def build_activity_split(X_tr_raw, y_act_tr, y_id_tr, X_te_raw, y_act_te, y_id_te):
    """
    Split A (Activity Recognition):
    Uses the official subject-independent test set (9 unseen subjects) and carves out
    4 subjects from the 21 training subjects as a subject-independent validation set.
    """
    unique_train_subjects = np.unique(y_id_tr)
    rng = np.random.default_rng(seed=42)
    val_subjects = rng.choice(unique_train_subjects, size=4, replace=False)

    val_mask = np.isin(y_id_tr, val_subjects)
    train_mask = ~val_mask

    X_train, y_train, id_train = X_tr_raw[train_mask], y_act_tr[train_mask], y_id_tr[train_mask]
    X_val, y_val, id_val = X_tr_raw[val_mask], y_act_tr[val_mask], y_id_tr[val_mask]
    X_test, y_test, id_test = X_te_raw, y_act_te, y_id_te

    X_train, X_val, X_test, mean, std = normalize_channels(X_train, X_val, X_test)

    return {
        "X_train": X_train, "y_train": y_train, "id_train": id_train,
        "X_val": X_val,     "y_val": y_val,     "id_val": id_val,
        "X_test": X_test,   "y_test": y_test,   "id_test": id_test,
        "mean": mean,       "std": std,
    }


def build_identity_split(X_all, y_act_all, y_id_all):
    """
    Split B (User Identity Inference - Closed-Set Temporal Split):
    All 30 subjects appear in train, val, and test. Each contiguous (subject, activity)
    block is split chronologically (70% train / 15% val / 15% test) while dropping
    1 boundary window at each cut to prevent 50%-overlap data leakage.
    """
    train_idx, val_idx, test_idx = [], [], []

    # Identify contiguous blocks where (subject_id, activity_id) remains constant
    n = len(y_id_all)
    block_starts = [0]
    for i in range(1, n):
        if y_id_all[i] != y_id_all[i - 1] or y_act_all[i] != y_act_all[i - 1]:
            block_starts.append(i)
    block_starts.append(n)

    for b in range(len(block_starts) - 1):
        start, end = block_starts[b], block_starts[b + 1]
        length = end - start
        if length < 6:
            # Too short to split safely with buffer gaps; keep in train
            train_idx.extend(range(start, end))
            continue

        tr_end = start + int(0.70 * length)
        # +1 buffer skips the overlapping window between train and val
        val_start = tr_end + 1
        val_end = val_start + max(1, int(0.15 * length))
        # +1 buffer skips the overlapping window between val and test
        te_start = val_end + 1

        if te_start < end:
            train_idx.extend(range(start, tr_end))
            val_idx.extend(range(val_start, val_end))
            test_idx.extend(range(te_start, end))
        else:
            train_idx.extend(range(start, end))

    X_train, y_train, act_train = X_all[train_idx], y_id_all[train_idx], y_act_all[train_idx]
    X_val, y_val, act_val = X_all[val_idx], y_id_all[val_idx], y_act_all[val_idx]
    X_test, y_test, act_test = X_all[test_idx], y_id_all[test_idx], y_act_all[test_idx]

    X_train, X_val, X_test, mean, std = normalize_channels(X_train, X_val, X_test)

    return {
        "X_train": X_train, "y_train": y_train, "act_train": act_train,
        "X_val": X_val,     "y_val": y_val,     "act_val": act_val,
        "X_test": X_test,   "y_test": y_test,   "act_test": act_test,
        "mean": mean,       "std": std,
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"Loading raw inertial signals from: {RAW_DIR}")

    X_tr_raw, y_act_tr, y_id_tr = load_partition("train")
    X_te_raw, y_act_te, y_id_te = load_partition("test")

    # Sanity checks
    assert not np.isnan(X_tr_raw).any() and not np.isnan(X_te_raw).any(), "NaN values detected!"
    print(f"Raw Train shape: {X_tr_raw.shape} | Raw Test shape: {X_te_raw.shape}")

    # 1. Build & save Activity Recognition split (Subject-Independent)
    act_data = build_activity_split(X_tr_raw, y_act_tr, y_id_tr, X_te_raw, y_act_te, y_id_te)
    act_path = os.path.join(OUT_DIR, "activity_split.npz")
    np.savez_compressed(act_path, **act_data)
    print(
        f"[Split A - Activity] Saved to {act_path}\n"
        f"  Train: {act_data['X_train'].shape} (17 subjects) | "
        f"Val: {act_data['X_val'].shape} (4 subjects) | "
        f"Test: {act_data['X_test'].shape} (9 unseen subjects)"
    )

    # 2. Build & save User Identity split (Closed-Set Temporal, Overlap-Free)
    X_all = np.concatenate([X_tr_raw, X_te_raw], axis=0)
    y_act_all = np.concatenate([y_act_tr, y_act_te], axis=0)
    y_id_all = np.concatenate([y_id_tr, y_id_te], axis=0)

    id_data = build_identity_split(X_all, y_act_all, y_id_all)
    id_path = os.path.join(OUT_DIR, "identity_split.npz")
    np.savez_compressed(id_path, **id_data)
    print(
        f"[Split B - Identity] Saved to {id_path}\n"
        f"  Train: {id_data['X_train'].shape} ({len(np.unique(id_data['y_train']))} subjects) | "
        f"Val: {id_data['X_val'].shape} ({len(np.unique(id_data['y_val']))} subjects) | "
        f"Test: {id_data['X_test'].shape} ({len(np.unique(id_data['y_test']))} subjects)"
    )


if __name__ == "__main__":
    main()