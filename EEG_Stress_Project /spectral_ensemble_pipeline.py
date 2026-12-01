#!/usr/bin/env python3
"""Spectral-feature ensemble for binary EEG stress epochs, with subject-held-out
evaluation at both the epoch level and the recording level.

Why two levels: in this dataset the label is defined per *recording file*
(relaxed-music vs. stress-task sessions), and roughly 87% of epochs belong to
the stress class. Raw epoch accuracy is therefore dominated by the majority
class (~0.86), while a per-recording decision is the natural prediction unit
and separates the classes far more reliably.

Feature set: log band power (delta/theta/alpha/beta/gamma) + total power +
within-channel ratios per channel. Model: soft-voting ensemble of
LogisticRegression + SVC + GradientBoosting.

NPZ: X=(epochs, channels, samples), y=(epochs,), channels=(channels,), sfreq
CSV manifest: subject_id, file_path, label (one row per epoch, aligned to NPZ)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import GradientBoostingClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
)


ROOT = Path(__file__).resolve().parent

BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "gamma": (30.0, 45.0),
}


def extract_features(X, sfreq):
    """Log band-power + per-channel ratios for every epoch.

    X: (epochs, channels, samples) -> (epochs, features)
    """
    freqs, psd = welch(X, fs=sfreq, nperseg=min(256, X.shape[-1]), axis=-1)
    band_logs = []
    for lo, hi in BANDS.values():
        mask = (freqs >= lo) & (freqs < hi)
        power = np.trapz(psd[..., mask], freqs[mask], axis=-1)  # (epochs, channels)
        band_logs.append(np.log10(power + 1e-12))
    band_logs = np.stack(band_logs, axis=-1)  # (epochs, channels, bands)

    total = np.log10(np.trapz(psd, freqs, axis=-1) + 1e-12)[..., None]  # (epochs, ch, 1)
    _, theta, alpha, beta, _ = (band_logs[..., i] for i in range(5))
    ratios = np.stack(
        [theta - alpha, theta - beta, alpha - beta, (theta + alpha) / 2.0 - beta],
        axis=-1,
    )  # (epochs, channels, 4)

    feats = np.concatenate([band_logs, total, ratios], axis=-1)  # (epochs, ch, 10)
    return feats.reshape(len(X), -1).astype(np.float32)


def build_model(seed):
    """Soft-voting ensemble of complementary spectral-feature classifiers."""
    return VotingClassifier(
        estimators=[
            (
                "lr",
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(max_iter=2000, class_weight="balanced"),
                ),
            ),
            (
                "svc",
                make_pipeline(
                    StandardScaler(),
                    SVC(class_weight="balanced", probability=True, random_state=seed),
                ),
            ),
            ("gb", GradientBoostingClassifier(random_state=seed)),
        ],
        voting="soft",
    )


def metrics(actual, predicted):
    return {
        "n": int(len(actual)),
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            actual, predicted, labels=[0, 1]
        ).tolist(),
    }


def recording_decisions(proba, recordings, threshold):
    """Mean P(stress) per recording -> binary decision; returns per-epoch labels."""
    unique = pd.unique(recordings)
    decision = {
        rec: int(proba[recordings == rec].mean() >= threshold) for rec in unique
    }
    return np.array([decision[rec] for rec in recordings]), decision


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate a spectral-feature ensemble on EEG epochs."
    )
    parser.add_argument(
        "--epochs-file", type=Path,
        default=ROOT / "processed/epochs/EEG_Recordings_epochs.npz",
    )
    parser.add_argument(
        "--manifest", type=Path,
        default=ROOT / "processed/labels/EEG_Recordings_epoch_manifest.csv",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=ROOT / "results/spectral_ensemble_subject_holdout",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        parser.error("--test-size must be between 0 and 1.")
    if not args.epochs_file.is_file():
        parser.error(f"Epoch file not found: {args.epochs_file}")
    if not args.manifest.is_file():
        parser.error(f"Manifest not found: {args.manifest}")

    with np.load(args.epochs_file, allow_pickle=False) as data:
        missing = {"X", "y", "channels", "sfreq"} - set(data.files)
        if missing:
            parser.error(f"Epoch file is missing arrays: {sorted(missing)}")
        X = np.asarray(data["X"], dtype=np.float32)
        y = np.asarray(data["y"], dtype=np.int64)
        channels = data["channels"].astype(str).tolist()
        sfreq = int(data["sfreq"])

    if X.ndim != 3 or len(y) != len(X) or len(channels) != X.shape[1]:
        parser.error("Expected X=(epochs, channels, samples) with matching y/channels.")
    if set(np.unique(y)) != {0, 1}:
        parser.error(f"Expected both binary labels 0 and 1; found {np.unique(y).tolist()}.")

    manifest = pd.read_csv(args.manifest)
    required = {"subject_id", "file_path", "label"}
    missing_columns = required - set(manifest.columns)
    if missing_columns:
        parser.error(
            f"Manifest is missing columns: {sorted(missing_columns)} "
            "(file_path is needed for the recording-level decision)."
        )
    if len(manifest) != len(y):
        parser.error(f"Manifest has {len(manifest)} rows but NPZ has {len(y)} epochs.")
    manifest_y = pd.to_numeric(manifest["label"], errors="raise").to_numpy(dtype=np.int64)
    if not np.array_equal(manifest_y, y):
        parser.error("Manifest labels do not match the NPZ labels.")
    subjects = manifest["subject_id"].astype("string").str.strip()
    if subjects.isna().any() or subjects.eq("").any():
        parser.error("Manifest contains missing subject IDs.")
    groups = subjects.to_numpy()
    recordings = manifest["file_path"].astype(str).to_numpy()

    # Subject-held-out split: train vs test.
    outer = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    train_idx, test_idx = next(outer.split(X, y, groups=groups))

    for name, indices in (("training", train_idx), ("test", test_idx)):
        if set(np.unique(y[indices])) != {0, 1}:
            parser.error(
                f"The {name} subject split does not contain both labels; "
                "try a different --seed or --test-size."
            )

    features = extract_features(X, sfreq)
    model = build_model(args.seed)
    model.fit(features[train_idx], y[train_idx])

    train_proba = model.predict_proba(features[train_idx])[:, 1]
    test_proba = model.predict_proba(features[test_idx])[:, 1]

    # ---- Epoch level (threshold fixed at 0.5) ----
    epoch_pred = (test_proba >= 0.5).astype(int)
    epoch_metrics = metrics(y[test_idx], epoch_pred)

    # ---- Recording level ----
    # The threshold is chosen on the TRAINING recordings only (never the test
    # set), by maximising balanced accuracy over whole recordings.
    train_recordings = recordings[train_idx]
    grid = np.linspace(0.05, 0.95, 181)
    best_threshold, best_score = 0.5, -1.0
    for t in grid:
        rec_pred, _ = recording_decisions(train_proba, train_recordings, t)
        score = balanced_accuracy_score(y[train_idx], rec_pred)
        if score > best_score:
            best_threshold, best_score = float(t), score

    test_recordings = recordings[test_idx]
    rec_pred, decisions = recording_decisions(test_proba, test_recordings, best_threshold)
    recording_metrics = metrics(y[test_idx], rec_pred)
    unique_test_recordings = pd.unique(test_recordings)
    recording_metrics["n_recordings"] = int(len(unique_test_recordings))
    recording_metrics["recordings_correct"] = int(
        sum(decisions[rec] == y[test_idx][test_recordings == rec][0]
            for rec in unique_test_recordings)
    )

    scores = {
        "protocol": "group_shuffle_subject_holdout",
        "model": "soft_vote(logreg+svc+gradboosting)",
        "features": "log band power (delta/theta/alpha/beta/gamma) + total + ratios",
        "seed": args.seed,
        "epochs_total": int(len(y)),
        "epochs_train": int(len(train_idx)),
        "epochs_test": int(len(test_idx)),
        "subjects_total": int(subjects.nunique()),
        "subjects_train": int(subjects.iloc[train_idx].nunique()),
        "subjects_test": int(subjects.iloc[test_idx].nunique()),
        "channels": channels,
        "sfreq": sfreq,
        "majority_baseline_accuracy": float(
            max(np.bincount(y[test_idx], minlength=2)) / len(test_idx)
        ),
        "epoch_level": epoch_metrics,
        "recording_level": {
            "threshold_from_training_recordings": best_threshold,
            "training_balanced_accuracy_at_threshold": float(best_score),
            **recording_metrics,
            "note": "Each recording is predicted once from the mean stress "
                    "probability of its epochs; every epoch inherits that decision. "
                    "The threshold is tuned on training recordings only.",
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    predictions_path = args.output_dir / "predictions.csv"
    pd.DataFrame(
        {
            "epoch_index": test_idx,
            "subject_id": subjects.iloc[test_idx].to_numpy(),
            "file_path": test_recordings,
            "true_label": y[test_idx],
            "epoch_level_prediction": epoch_pred,
            "recording_level_prediction": rec_pred,
        }
    ).to_csv(predictions_path, index=False)
    scores["metrics_file"] = str(metrics_path)
    scores["predictions_file"] = str(predictions_path)
    metrics_path.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
