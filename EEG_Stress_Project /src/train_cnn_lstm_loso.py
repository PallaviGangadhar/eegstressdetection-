#!/usr/bin/env python3
"""
LOSO CNN-LSTM baseline for preprocessed EEG epochs in NPZ format.

Required NPZ keys:
  X: (epochs, channels, samples)
  y: (epochs,) binary labels 0/1
  subject_id: (epochs,) participant IDs

Optional:
  channels, sfreq

This is a CNN-LSTM baseline, NOT WS-KAN-EEGNet.
Standardization is fitted on each training fold only.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, confusion_matrix
)


class EEGCNNLSTM(nn.Module):
    def __init__(self, n_channels, n_samples):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32), nn.ELU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64), nn.ELU(), nn.MaxPool1d(2),
            nn.Dropout(0.25),
        )
        self.lstm = nn.LSTM(
            input_size=64, hidden_size=64, num_layers=1,
            batch_first=True, bidirectional=True
        )
        self.classifier = nn.Sequential(
            nn.Linear(128, 64), nn.ELU(), nn.Dropout(0.35),
            nn.Linear(64, 2)
        )

    def forward(self, x):
        z = self.features(x)          # B,C,T
        z = z.transpose(1, 2)         # B,T,C
        z, _ = self.lstm(z)
        z = z.mean(dim=1)
        return self.classifier(z)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Input epochs .npz")
    ap.add_argument("--out", default="results_loso", help="Output directory")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--scheduler", choices=["cosine", "none"], default="cosine",
                    help="LR schedule; cosine annealing helps accuracy with longer training")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-folds", type=int, default=0,
                    help="0=all participants; use a small number only for a quick smoke test")
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                    help="Compute device; 'auto' picks cuda > mps > cpu")
    ap.add_argument("--shard-index", type=int, default=0,
                    help="This worker's shard index (0-based) when splitting folds across processes")
    ap.add_argument("--shard-count", type=int, default=1,
                    help="Total number of parallel workers; each runs folds[shard-index::shard-count]")
    ap.add_argument("--fold-start", type=int, default=0,
                    help="First fold index to run (0-based, inclusive) before sharding")
    ap.add_argument("--fold-end", type=int, default=0,
                    help="Fold index to stop at (0-based, exclusive); 0 = all folds")
    args = ap.parse_args()

    set_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    print(f"Device: {device}", flush=True)

    with np.load(args.data, allow_pickle=True) as d:
        for k in ("X", "y", "subject_id"):
            if k not in d.files:
                raise ValueError(f"NPZ missing required key: {k}")
        X = np.asarray(d["X"], dtype=np.float32)
        y = np.asarray(d["y"], dtype=np.int64).reshape(-1)
        groups = np.asarray(d["subject_id"]).astype(str).reshape(-1)
        channels = d["channels"].tolist() if "channels" in d.files else None

    if X.ndim != 3 or len(X) != len(y) or len(y) != len(groups):
        raise ValueError(f"Incompatible shapes: X={X.shape}, y={y.shape}, groups={groups.shape}")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN/Inf")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"Expected binary labels 0/1; found {np.unique(y)}")
    if np.any(np.isin(groups, ["", "nan", "None", "unknown"])):
        raise ValueError("Missing participant IDs: LOSO cannot be run safely.")
    participants = np.unique(groups)
    if len(participants) < 3:
        raise ValueError("Need at least 3 participants for LOSO evaluation.")

    print(f"Data: {X.shape}; participants: {len(participants)}; "
          f"labels: {dict(zip(*np.unique(y, return_counts=True)))}", flush=True)
    if channels is not None:
        print(f"Channels: {channels}", flush=True)

    logo = LeaveOneGroupOut()
    rows = []
    all_true, all_pred = [], []
    folds = list(logo.split(X, y, groups))
    if args.max_folds > 0:
        folds = folds[:args.max_folds]
    base = args.fold_start
    end = args.fold_end if args.fold_end > 0 else len(folds)
    folds = folds[args.fold_start:end]
    if args.shard_count > 1:
        if not (0 <= args.shard_index < args.shard_count):
            raise ValueError("--shard-index must be in [0, --shard-count)")
        folds = folds[args.shard_index::args.shard_count]
        print(f"Shard {args.shard_index}/{args.shard_count}: {len(folds)} folds", flush=True)

    for i, (tr, te) in enumerate(folds, 1):
        fold = base + args.shard_index + 1 + (i - 1) * args.shard_count
        heldout = str(groups[te[0]])
        # Fit per-channel normalization on training epochs only.
        mean = X[tr].mean(axis=(0, 2), keepdims=True)
        std = X[tr].std(axis=(0, 2), keepdims=True)
        std[std < 1e-6] = 1.0
        xtr = np.nan_to_num((X[tr] - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)
        xte = np.nan_to_num((X[te] - mean) / std, nan=0.0, posinf=0.0, neginf=0.0)

        # Tensors stay on CPU; batches are moved to the device (safe for MPS memory limits).
        xtr_t = torch.from_numpy(xtr)
        ytr_t = torch.from_numpy(y[tr])
        xte_t = torch.from_numpy(xte)

        model = EEGCNNLSTM(X.shape[1], X.shape[2]).to(device)
        counts = np.bincount(y[tr], minlength=2).astype(np.float32)
        weights = counts.sum() / np.maximum(2.0 * counts, 1.0)
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor(weights, dtype=torch.float32, device=device)
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

        n_train = len(xtr_t)
        bs = args.batch_size
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
                     if args.scheduler == "cosine" else None)
        model.train()
        for epoch in range(args.epochs):
            perm = torch.randperm(n_train)
            for start in range(0, n_train, bs):
                idx = perm[start:start + bs]
                xb = xtr_t[idx].to(device)
                yb = ytr_t[idx].to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()

        model.eval()
        preds = []
        with torch.inference_mode():
            for start in range(0, len(xte_t), bs):
                xb = xte_t[start:start + bs].to(device)
                preds.extend(model(xb).argmax(dim=1).cpu().numpy().tolist())

        pred = np.asarray(preds, dtype=np.int64)
        truth = y[te]
        cm = confusion_matrix(truth, pred, labels=[0, 1])
        row = {
            "fold": fold, "heldout_subject": heldout, "n_test": len(te),
            "accuracy": accuracy_score(truth, pred),
            "balanced_accuracy": balanced_accuracy_score(truth, pred),
            "precision_macro": precision_score(truth, pred, average="macro", zero_division=0),
            "recall_macro": recall_score(truth, pred, average="macro", zero_division=0),
            "f1_macro": f1_score(truth, pred, average="macro", zero_division=0),
            "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        }
        rows.append(row)
        all_true.extend(truth.tolist())
        all_pred.extend(pred.tolist())
        print(
            f"Fold {fold}/{len(folds)} | subject={heldout} | "
            f"acc={row['accuracy']:.4f} | bal_acc={row['balanced_accuracy']:.4f} | "
            f"F1_macro={row['f1_macro']:.4f} | CM={cm.tolist()}",
            flush=True
        )

    fields = list(rows[0].keys())
    with (out / "loso_fold_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    overall_cm = confusion_matrix(all_true, all_pred, labels=[0, 1])
    summary = {
        "folds_completed": len(rows),
        "participants_total": len(participants),
        "epochs_total": int(len(X)),
        "accuracy_pooled": accuracy_score(all_true, all_pred),
        "balanced_accuracy_pooled": balanced_accuracy_score(all_true, all_pred),
        "precision_macro_pooled": precision_score(all_true, all_pred, average="macro", zero_division=0),
        "recall_macro_pooled": recall_score(all_true, all_pred, average="macro", zero_division=0),
        "f1_macro_pooled": f1_score(all_true, all_pred, average="macro", zero_division=0),
        "confusion_matrix_labels_0_1": overall_cm.tolist(),
        "note": "CNN-LSTM baseline; not WS-KAN-EEGNet. Metrics reflect the supplied labels."
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\nFINAL POOLED LOSO RESULTS")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved results in: {out.resolve()}")


if __name__ == "__main__":
    main()
