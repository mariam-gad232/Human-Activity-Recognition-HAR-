"""
CNN-LSTM for Human Activity Recognition (HAR)
=============================================
Dataset : UCI HAR Dataset
         https://archive.ics.uci.edu/ml/datasets/human+activity+recognition+using+smartphones

Activities (6 classes):
  0 - Walking
  1 - Walking Upstairs
  2 - Walking Downstairs
  3 - Sitting
  4 - Standing
  5 - Laying

Input  : (batch, 128 timesteps, 9 channels)  — accel + gyro + body_accel XYZ
Output : (batch, 6)  — softmax class probabilities

Requirements:
  pip install torch torchvision numpy scikit-learn matplotlib seaborn tqdm
"""

import os
import math
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    accuracy_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# 0.  Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Dataset  (UCI HAR loader + synthetic fallback)
# ─────────────────────────────────────────────────────────────────────────────

ACTIVITY_NAMES = [
    "Walking", "Upstairs", "Downstairs",
    "Sitting", "Standing", "Laying",
]


def load_uci_har(data_dir: str):
    """
    Load the UCI HAR dataset from the directory produced by unzipping
    'UCI HAR Dataset.zip'.

    Expected layout:
        data_dir/
            train/
                Inertial Signals/
                    body_acc_x_train.txt  ... (9 signal files)
                y_train.txt
            test/
                Inertial Signals/
                    body_acc_x_test.txt   ...
                y_test.txt

    Returns
    -------
    X_train : (7352, 128, 9)
    y_train : (7352,)
    X_test  : (2947, 128, 9)
    y_test  : (2947,)
    """
    SIGNALS = [
        "body_acc_x",  "body_acc_y",  "body_acc_z",
        "body_gyro_x", "body_gyro_y", "body_gyro_z",
        "total_acc_x", "total_acc_y", "total_acc_z",
    ]

    def _load_signals(split):
        sig_dir = Path(data_dir) / split / "Inertial Signals"
        arrays = []
        for sig in SIGNALS:
            fpath = sig_dir / f"{sig}_{split}.txt"
            arrays.append(np.loadtxt(fpath))   # (N, 128)
        return np.stack(arrays, axis=-1)        # (N, 128, 9)

    def _load_labels(split):
        fpath = Path(data_dir) / split / f"y_{split}.txt"
        return np.loadtxt(fpath, dtype=int) - 1  # 0-indexed

    X_train = _load_signals("train")
    y_train = _load_labels("train")
    X_test  = _load_signals("test")
    y_test  = _load_labels("test")
    return X_train, y_train, X_test, y_test


def make_synthetic_dataset(n_train=7000, n_test=2000,
                            timesteps=128, n_channels=9, n_classes=6):
    """
    Generate a synthetic HAR-like dataset when the real data is unavailable.
    Each class has a distinct dominant frequency so the model can learn.
    """
    def _make(n):
        X = np.zeros((n, timesteps, n_channels), dtype=np.float32)
        y = np.zeros(n, dtype=int)
        t = np.linspace(0, 1, timesteps)
        for i in range(n):
            cls = i % n_classes
            y[i] = cls
            freq = 1.0 + cls * 1.5          # class-specific frequency
            amp  = 0.3 + cls * 0.12
            for c in range(n_channels):
                phase = c * 0.4
                X[i, :, c] = (
                    amp * np.sin(2 * np.pi * freq * t + phase)
                    + 0.05 * np.random.randn(timesteps)
                )
        idx = np.random.permutation(n)
        return X[idx], y[idx]

    X_train, y_train = _make(n_train)
    X_test,  y_test  = _make(n_test)
    return X_train, y_train, X_test, y_test


class HARDataset(Dataset):
    """
    Wraps pre-windowed HAR numpy arrays.

    Parameters
    ----------
    X : np.ndarray  (N, timesteps, channels)
    y : np.ndarray  (N,)  integer class labels
    augment : bool  — apply light noise augmentation during training
    """

    def __init__(self, X, y, augment: bool = False):
        # Normalize each channel independently (zero-mean, unit-variance)
        self.X = torch.from_numpy(
            self._normalize(X.astype(np.float32))
        )
        self.y = torch.from_numpy(y.astype(np.int64))
        self.augment = augment

    @staticmethod
    def _normalize(X):
        mean = X.mean(axis=(0, 1), keepdims=True)
        std  = X.std(axis=(0, 1), keepdims=True) + 1e-8
        return (X - mean) / std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = self.X[idx]
        if self.augment:
            x = x + torch.randn_like(x) * 0.02   # Gaussian noise
            if random.random() < 0.5:             # random time-flip
                x = x.flip(0)
        return x, self.y[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Model
# ─────────────────────────────────────────────────────────────────────────────

class CNNLSTM_HAR(nn.Module):
    """
    CNN-LSTM for Human Activity Recognition.

    Architecture
    ------------
    CNN Feature Extractor
        Conv1D(9→64, k=3)  → BN → ReLU → MaxPool(2)     # (B,64,64)
        Conv1D(64→128, k=3) → BN → ReLU → MaxPool(2)    # (B,128,32)

    LSTM Temporal Encoder
        LSTM(128→128, 2-layer stacked, dropout=0.3)      # (B,32,128)
        LSTM(128→64)                                      # (B,32,64)
        take last hidden state                            # (B,64)

    Classifier Head
        Dropout(0.3) → Linear(64→64) → ReLU → Linear(64→n_classes)

    Parameters
    ----------
    n_channels : int   — number of sensor channels (default 9)
    n_classes  : int   — number of activity classes  (default 6)
    cnn_filters: list  — output channels for each Conv1D block
    lstm_units : list  — hidden size for each LSTM layer
    dropout    : float — dropout probability
    """

    def __init__(
        self,
        n_channels: int = 9,
        n_classes:  int = 6,
        cnn_filters=(64, 128),
        lstm_units=(128, 64),
        dropout: float = 0.3,
    ):
        super().__init__()

        # ── CNN Feature Extractor ──────────────────────────────────────────
        self.cnn = nn.Sequential(
            # Block 1
            nn.Conv1d(n_channels, cnn_filters[0], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_filters[0]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),                              # T/2

            # Block 2
            nn.Conv1d(cnn_filters[0], cnn_filters[1], kernel_size=3, padding=1),
            nn.BatchNorm1d(cnn_filters[1]),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),                              # T/4
        )

        # ── LSTM Temporal Encoder ──────────────────────────────────────────
        # Stack manually so we can take intermediate hidden states if needed
        self.lstm1 = nn.LSTM(
            input_size=cnn_filters[-1],
            hidden_size=lstm_units[0],
            num_layers=1,
            batch_first=True,
            dropout=0,
        )
        self.lstm_drop = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(
            input_size=lstm_units[0],
            hidden_size=lstm_units[1],
            num_layers=1,
            batch_first=True,
        )

        # ── Classifier Head ────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(lstm_units[-1], 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def forward(self, x):
        """
        x : (B, T, C)  — batch × timesteps × channels
        returns logits (B, n_classes)
        """
        # Conv1D expects (B, C, T)
        x = x.permute(0, 2, 1)
        x = self.cnn(x)                   # (B, 128, T//4)

        # LSTM expects (B, T, C)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)              # (B, T//4, 128)
        x = self.lstm_drop(x)
        x, _ = self.lstm2(x)              # (B, T//4, 64)

        x = x[:, -1, :]                   # last timestep → (B, 64)
        return self.classifier(x)         # (B, n_classes)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Training helpers
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, criterion, device, scaler=None):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)

        if scaler is not None:                   # mixed precision
            with torch.cuda.amp.autocast():
                logits = model(X)
                loss   = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(X)
            loss   = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item() * len(y)
        correct    += (logits.argmax(1) == y).sum().item()
        total      += len(y)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        loss   = criterion(logits, y)
        preds  = logits.argmax(1)

        total_loss += loss.item() * len(y)
        correct    += (preds == y).sum().item()
        total      += len(y)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    acc  = correct / total
    loss = total_loss / total
    f1   = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return loss, acc, f1, np.array(all_preds), np.array(all_labels)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def plot_training_curves(history: dict, save_path: str = "training_curves.png"):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    epochs = range(1, len(history["train_acc"]) + 1)

    ax1.plot(epochs, history["train_acc"], label="Train", color="#534AB7")
    ax1.plot(epochs, history["val_acc"],   label="Val",   color="#534AB7", linestyle="--")
    ax1.set_title("Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.set_ylim(0, 1.05)
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_loss"], label="Train", color="#D85A30")
    ax2.plot(epochs, history["val_loss"],   label="Val",   color="#D85A30", linestyle="--")
    ax2.set_title("Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved training curves → {save_path}")


def plot_confusion_matrix(y_true, y_pred, class_names,
                           save_path: str = "confusion_matrix.png"):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Purples",
        xticklabels=class_names, yticklabels=class_names,
        ax=ax, vmin=0, vmax=1,
        linewidths=0.5, linecolor="white",
    )
    ax.set_title("Normalised Confusion Matrix", fontsize=14, pad=12)
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved confusion matrix  → {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Main training script
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Config ────────────────────────────────────────────────────────────
    UCI_DATA_DIR = "./UCI HAR Dataset"   # set to your extracted dataset path
    BATCH_SIZE   = 64
    EPOCHS       = 50
    LR           = 1e-3
    WEIGHT_DECAY = 1e-4
    DROPOUT      = 0.3
    N_WORKERS    = 0                     # set to 4 on Linux/Mac
    DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("  CNN-LSTM Human Activity Recognition")
    print("=" * 60)
    print(f"  Device : {DEVICE}")

    # ── Load data ─────────────────────────────────────────────────────────
    if Path(UCI_DATA_DIR).exists():
        print(f"  Loading UCI HAR from: {UCI_DATA_DIR}")
        X_train, y_train, X_test, y_test = load_uci_har(UCI_DATA_DIR)
    else:
        print("  UCI HAR directory not found — using synthetic data.")
        print(f"  (Download from https://archive.ics.uci.edu/ml/datasets/"
              f"human+activity+recognition+using+smartphones)")
        X_train, y_train, X_test, y_test = make_synthetic_dataset()

    print(f"  Train : {X_train.shape}  labels {y_train.shape}")
    print(f"  Test  : {X_test.shape}   labels {y_test.shape}")

    # ── DataLoaders ───────────────────────────────────────────────────────
    train_ds = HARDataset(X_train, y_train, augment=True)
    test_ds  = HARDataset(X_test,  y_test,  augment=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=N_WORKERS, pin_memory=DEVICE.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False,
        num_workers=N_WORKERS, pin_memory=DEVICE.type == "cuda",
    )

    # ── Model ─────────────────────────────────────────────────────────────
    n_channels = X_train.shape[2]
    n_classes  = len(np.unique(y_train))

    model = CNNLSTM_HAR(
        n_channels=n_channels,
        n_classes=n_classes,
        cnn_filters=(64, 128),
        lstm_units=(128, 64),
        dropout=DROPOUT,
    ).to(DEVICE)

    print(f"\n  Parameters : {model.count_parameters():,}")
    print(f"  Classes    : {n_classes}")

    # ── Optimizer, scheduler, loss ────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS, eta_min=1e-5
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    # Mixed precision (GPU only)
    scaler = torch.cuda.amp.GradScaler() if DEVICE.type == "cuda" else None

    # ── Training loop ─────────────────────────────────────────────────────
    history = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[], val_f1=[])
    best_val_acc = 0.0
    best_model_path = "best_model.pt"

    print("\n  Training\n  " + "-" * 56)
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, DEVICE, scaler
        )
        va_loss, va_acc, va_f1, _, _ = evaluate(
            model, test_loader, criterion, DEVICE
        )
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_f1"].append(va_f1)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), best_model_path)
            marker = " ★"
        else:
            marker = ""

        elapsed = time.time() - t0
        print(
            f"  [{epoch:02d}/{EPOCHS}]  "
            f"tr_loss={tr_loss:.4f}  tr_acc={tr_acc:.4f}  "
            f"val_loss={va_loss:.4f}  val_acc={va_acc:.4f}  "
            f"f1={va_f1:.4f}  ({elapsed:.1f}s){marker}"
        )

    # ── Final evaluation ──────────────────────────────────────────────────
    print("\n  Loading best checkpoint …")
    model.load_state_dict(torch.load(best_model_path, map_location=DEVICE))
    _, test_acc, test_f1, y_pred, y_true = evaluate(
        model, test_loader, criterion, DEVICE
    )

    print("\n" + "=" * 60)
    print("  Final Test Results")
    print("=" * 60)
    print(f"  Accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"  Macro F1 : {test_f1:.4f}")
    print()
    print(classification_report(
        y_true, y_pred,
        target_names=ACTIVITY_NAMES[:n_classes],
        digits=4,
    ))

    # ── Plots ─────────────────────────────────────────────────────────────
    print("  Saving plots …")
    plot_training_curves(history)
    plot_confusion_matrix(y_true, y_pred, ACTIVITY_NAMES[:n_classes])
    print("\n  Done.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Inference helper  (use after training)
# ─────────────────────────────────────────────────────────────────────────────

def predict(model, X: np.ndarray, device) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference on a batch of windows.

    Parameters
    ----------
    model  : trained CNNLSTM_HAR
    X      : np.ndarray  (N, 128, 9)  — raw (un-normalised) sensor windows
    device : torch.device

    Returns
    -------
    labels : (N,)  predicted class indices
    probs  : (N, n_classes)  softmax probabilities
    """
    model.eval()
    tensor = torch.from_numpy(X.astype(np.float32)).to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=-1).cpu().numpy()
    labels = probs.argmax(axis=1)
    return labels, probs


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    main()