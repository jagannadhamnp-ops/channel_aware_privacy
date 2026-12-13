import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

CHANNELS = [
    "body_acc_x", "body_acc_y", "body_acc_z",
    "body_gyro_x", "body_gyro_y", "body_gyro_z"
]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class HarMLP(nn.Module):
    def __init__(self, in_channels: int = 6, seq_len: int = 128, num_classes: int = 6):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_channels * seq_len, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Har1DCNN(nn.Module):
    def __init__(self, in_channels: int = 6, num_classes: int = 6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate_model(model, loader, device):
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            logits = model(xb)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_targets.append(yb.numpy())
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    return acc, macro_f1


def train_and_eval(model_cls, task_name: str, npz_path: str, epochs: int = 40, batch_size: int = 64):
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(npz_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    num_classes = len(np.unique(y_train))
    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long)),
        batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long)),
        batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long)),
        batch_size=batch_size, shuffle=False
    )

    model = model_cls(in_channels=6, num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    best_val_f1 = -1.0
    best_state = None
    patience_counter = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        val_acc, val_f1 = evaluate_model(model, val_loader, device)
        scheduler.step(val_f1)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= 10:
                break

    model.load_state_dict(best_state)
    val_acc, val_f1 = evaluate_model(model, val_loader, device)
    test_acc, test_f1 = evaluate_model(model, test_loader, device)

    os.makedirs("results", exist_ok=True)
    ckpt_name = f"results/{model.__class__.__name__.lower()}_{task_name.lower()}_baseline.pt"
    torch.save(best_state, ckpt_name)

    return model, (X_val, y_val), {
        "Task": task_name,
        "Model": model.__class__.__name__,
        "Val_Acc": round(val_acc * 100, 2),
        "Val_Macro_F1": round(val_f1 * 100, 2),
        "Test_Acc": round(test_acc * 100, 2),
        "Test_Macro_F1": round(test_f1 * 100, 2),
    }


def compute_channel_sensitivity(model, X_val: np.ndarray, y_val: np.ndarray, task_name: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    x_tensor = torch.tensor(X_val, dtype=torch.float32, device=device, requires_grad=True)
    y_tensor = torch.tensor(y_val, dtype=torch.long, device=device)

    logits = model(x_tensor)
    loss = nn.CrossEntropyLoss()(logits, y_tensor)
    loss.backward()

    # 1. Input gradient L2 norm per channel
    grads = x_tensor.grad.detach().cpu().numpy()  # (N, 6, 128)
    grad_norms = np.mean(np.linalg.norm(grads, axis=2), axis=0)
    grad_norm_share = grad_norms / np.sum(grad_norms)

    # 2. Zero-ablation F1 drop per channel
    base_preds = torch.argmax(logits.detach(), dim=1).cpu().numpy()
    base_f1 = f1_score(y_val, base_preds, average="macro")

    ablation_drops = []
    with torch.no_grad():
        for ch_idx in range(6):
            x_masked = x_tensor.detach().clone()
            x_masked[:, ch_idx, :] = 0.0
            masked_preds = torch.argmax(model(x_masked), dim=1).cpu().numpy()
            masked_f1 = f1_score(y_val, masked_preds, average="macro")
            ablation_drops.append(max(0.0, (base_f1 - masked_f1) * 100))

    rows = []
    for idx, ch_name in enumerate(CHANNELS):
        rows.append({
            "Task": task_name,
            "Channel": ch_name,
            "Grad_Sensitivity_Share": round(float(grad_norm_share[idx]), 4),
            "Ablation_F1_Drop_Pct": round(float(ablation_drops[idx]), 2),
        })
    return rows


if __name__ == "__main__":
    results = []
    sensitivity_rows = []

    splits = [
        ("Activity", "Data/Processed/activity_split.npz"),
        ("Identity", "Data/Processed/identity_split.npz"),
    ]

    for task_name, npz_path in splits:
        for model_cls in [HarMLP, Har1DCNN]:
            model, (X_val, y_val), metrics = train_and_eval(model_cls, task_name, npz_path)
            results.append(metrics)
            print(f"[{task_name} | {metrics['Model']}] Val F1: {metrics['Val_Macro_F1']}% | Test Acc: {metrics['Test_Acc']}% | Test F1: {metrics['Test_Macro_F1']}%")

            if model_cls is Har1DCNN:
                sensitivity_rows.extend(compute_channel_sensitivity(model, X_val, y_val, task_name))

    df_res = pd.DataFrame(results)
    df_res.to_csv("results/week3_deep_baselines.csv", index=False)

    df_sens = pd.DataFrame(sensitivity_rows)
    # Pivot side-by-side to highlight Activity vs Identity channel asymmetry
    pivoted = df_sens.pivot(index="Channel", columns="Task", values=["Grad_Sensitivity_Share", "Ablation_F1_Drop_Pct"])
    pivoted.columns = [f"{col[1]}_{col[0]}" for col in pivoted.columns]
    pivoted = pivoted.reindex(CHANNELS).reset_index()
    pivoted["Identity_to_Activity_Grad_Ratio"] = (
        pivoted["Identity_Grad_Sensitivity_Share"] / (pivoted["Activity_Grad_Sensitivity_Share"] + 1e-8)
    ).round(3)
    pivoted.to_csv("results/week3_channel_sensitivity.csv", index=False)

    print("\n--- Saved Week 3 Baselines ---")
    print(df_res.to_string(index=False))
    print("\n--- Saved Deep Channel Asymmetry (1D-CNN) ---")
    print(pivoted.to_string(index=False))