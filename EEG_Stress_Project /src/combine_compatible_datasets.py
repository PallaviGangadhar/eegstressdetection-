#!/usr/bin/env python3
"""
Strictly validate and combine preprocessed EEG datasets stored as NPZ files.

Expected keys in each NPZ:
  X           (epochs, channels, samples)
  y           (epochs,) with binary labels 0/1
  subject_id  (epochs,) with verified participant IDs
  channels    (channels,) channel names
  sfreq       scalar sampling frequency

The script does NOT infer labels, participant IDs, or channel equivalence.
All datasets must already use the same label meaning:
  0 = relaxation, 1 = stress
"""

import argparse
from pathlib import Path
import numpy as np

REQUIRED = {"X", "y", "subject_id", "channels", "sfreq"}


def scalar(value):
    arr = np.asarray(value)
    return arr.item() if arr.size == 1 else value


def load_dataset(path, name, expected_channels=None, expected_sfreq=None):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{name}: file not found: {path}")

    with np.load(path, allow_pickle=True) as z:
        missing = REQUIRED - set(z.files)
        if missing:
            raise ValueError(f"{name}: missing NPZ keys: {sorted(missing)}")
        X = np.asarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"]).reshape(-1)
        sid = np.asarray(z["subject_id"]).reshape(-1).astype(str)
        channels = [str(c) for c in np.asarray(z["channels"]).reshape(-1)]
        sfreq = float(scalar(z["sfreq"]))

    if X.ndim != 3:
        raise ValueError(f"{name}: X must be 3D (epochs, channels, samples); got {X.shape}")
    n = X.shape[0]
    if len(y) != n or len(sid) != n:
        raise ValueError(f"{name}: X/y/subject_id row counts differ: {n}/{len(y)}/{len(sid)}")
    if X.shape[1] != len(channels):
        raise ValueError(f"{name}: channel count does not match X.shape[1]")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: X contains NaN or infinite values")
    if np.any(np.isin(sid, ["", "nan", "None", "unknown"])):
        raise ValueError(f"{name}: missing or unverified subject IDs detected")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{name}: labels must be only 0/1; found {np.unique(y)}")
    if expected_channels is not None and channels != expected_channels:
        raise ValueError(
            f"{name}: channel order differs.\n"
            f"Expected: {expected_channels}\nFound:    {channels}"
        )
    if expected_sfreq is not None and not np.isclose(sfreq, expected_sfreq):
        raise ValueError(f"{name}: sampling rate {sfreq} != {expected_sfreq}")

    return X, y.astype(np.int64), sid, channels, sfreq


def main():
    p = argparse.ArgumentParser(description="Validate and combine compatible EEG NPZ datasets.")
    p.add_argument("--public", required=True, help="Public EEG dataset NPZ")
    p.add_argument("--sam40", required=True, help="SAM-40 preprocessed NPZ")
    p.add_argument("--own", required=True, help="Own 20-participant preprocessed NPZ")
    p.add_argument("--out", default="combined_eeg_datasets.npz", help="Output NPZ path")
    p.add_argument("--label-confirmed", action="store_true",
                   help="Confirm all three datasets use 0=relaxation and 1=stress")
    args = p.parse_args()

    if not args.label_confirmed:
        p.error("Before combining, verify label meaning for all datasets, then add --label-confirmed.")

    specs = [
        ("PUBLIC", args.public),
        ("SAM40", args.sam40),
        ("OWN", args.own),
    ]

    arrays, labels, subjects, dataset_ids = [], [], [], []
    canonical_channels, canonical_sfreq = None, None

    for name, path in specs:
        X, y, sid, channels, sfreq = load_dataset(
            path, name, canonical_channels, canonical_sfreq
        )
        if canonical_channels is None:
            canonical_channels, canonical_sfreq = channels, sfreq
        arrays.append(X)
        labels.append(y)
        subjects.append(sid)
        dataset_ids.append(np.full(len(y), name))

    X_all = np.concatenate(arrays, axis=0)
    y_all = np.concatenate(labels, axis=0)
    sid_all = np.concatenate(subjects, axis=0)
    dataset_id_all = np.concatenate(dataset_ids, axis=0)

    out = Path(args.out)
    np.savez_compressed(
        out,
        X=X_all,
        y=y_all,
        subject_id=sid_all,
        dataset_id=dataset_id_all,
        channels=np.asarray(canonical_channels),
        sfreq=canonical_sfreq,
    )

    print(f"Combined {len(X_all)} epochs from {len(specs)} datasets -> {out}")
    for (name, _), X in zip(specs, arrays):
        print(f"  {name}: {len(X)} epochs")
    print(f"  channels: {canonical_channels}")
    print(f"  sfreq: {canonical_sfreq}")
    print(f"  label counts [0, 1]: {np.bincount(y_all, minlength=2).tolist()}")


if __name__ == "__main__":
    main()