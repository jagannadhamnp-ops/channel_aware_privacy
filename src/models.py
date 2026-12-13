import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_DIR = os.path.join(BASE_DIR, "Data", "Processed")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CHANNEL_NAMES = [
    "body_acc_x",
    "body_acc_y",
    "body_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


def extract_channel_features(X: np.ndarray) -> np.ndarray:
    """
    Extracts interpretable time- and frequency-domain features independently
    from each of the 6 inertial channels.
    Input shape:  (N, 6, 128)
    Output shape: (N, 6 * 9) = (N, 54)
    """
    # Time-domain statistics across the 128-sample window (axis=2)
    mean = np.mean(X, axis=2)
    std = np.std(X, axis=2)
    minimum = np.min(X, axis=2)
    maximum = np.max(X, axis=2)
    rms = np.sqrt(np.mean(X ** 2, axis=2))
    iqr = np.percentile(X, 75, axis=2) - np.percentile(X, 25, axis=2)
    zero_crossings = np.sum(np.diff(np.signbit(X), axis=2), axis=2) / X.shape[2]

    # Frequency-domain statistics via real FFT
    fft_mag = np.abs(np.fft.rfft(X, axis=2))
    spectral_energy = np.mean(fft_mag ** 2, axis=2)
    dominant_freq = np.argmax(fft_mag[:, :, 1:], axis=2) + 1  # ignore DC component

    # Stack -> (N, 6, 9) then flatten -> (N, 54)
    features = np.stack(
        [mean, std, minimum, maximum, rms, iqr, zero_crossings, spectral_energy, dominant_freq],
        axis=2,
    )
    return features.reshape(X.shape[0], -1)


def train_and_evaluate_rf(task_name: str, npz_filename: str, seed: int = 42):
    """Trains a Random Forest baseline on clean data and evaluates Val & Test performance."""
    data = np.load(os.path.join(PROC_DIR, npz_filename))

    X_train_feat = extract_channel_features(data["X_train"])
    X_val_feat = extract_channel_features(data["X_val"])
    X_test_feat = extract_channel_features(data["X_test"])

    y_train = data["y_train"]
    y_val = data["y_val"]
    y_test = data["y_test"]

    clf = RandomForestClassifier(
        n_estimators=200,
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(X_train_feat, y_train)

    val_preds = clf.predict(X_val_feat)
    test_preds = clf.predict(X_test_feat)

    metrics = {
        "task": task_name,
        "model": "RandomForest",
        "val_accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
        "val_macro_f1": round(float(f1_score(y_val, val_preds, average="macro")), 4),
        "test_accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
        "test_macro_f1": round(float(f1_score(y_test, test_preds, average="macro")), 4),
    }

    # Compute per-channel importance (sum of the 9 features per channel)
    importances = clf.feature_importances_.reshape(6, 9).sum(axis=1)
    channel_imp = dict(zip(CHANNEL_NAMES, np.round(importances, 4)))

    # Save trained baseline model for later noise evaluation (Weeks 4-6)
    model_path = os.path.join(RESULTS_DIR, f"rf_{task_name.lower()}_baseline.joblib")
    joblib.dump(clf, model_path)

    return metrics, channel_imp


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Training Week 2 Random Forest Baselines (Clean Data)...\n")

    act_metrics, act_imp = train_and_evaluate_rf("Activity", "activity_split.npz")
    id_metrics, id_imp = train_and_evaluate_rf("Identity", "identity_split.npz")

    df = pd.DataFrame([act_metrics, id_metrics])
    csv_path = os.path.join(RESULTS_DIR, "week2_rf_baselines.csv")
    df.to_csv(csv_path, index=False)

    print("=== Week 2 Baseline Performance ===")
    print(df.to_string(index=False))

    print("\n=== Clean Channel Importance (Preview for Week 4) ===")
    imp_df = pd.DataFrame({"Activity_Importance": act_imp, "Identity_Importance": id_imp})
    print(imp_df)
    print(f"\nSaved baseline models and summary table to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()