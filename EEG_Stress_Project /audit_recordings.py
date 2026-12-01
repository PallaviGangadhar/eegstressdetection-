#!/usr/bin/env python3
"""Audit EEG .npz datasets before combining/training.

Usage:
  python audit_eeg_datasets.py /path/to/dataset1.npz /path/to/dataset2.npz

Expected arrays (names may vary):
  X: EEG epochs, shape (epochs, channels, samples)
  y: integer labels, shape (epochs,)
  subject_id: participant ID per epoch, shape (epochs,)
  channels: channel names, shape (channels,)
  sfreq: sampling frequency (scalar)

This script DOES NOT guess labels or participant IDs. Missing metadata is reported.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np

ALIASES = {
    "X": ("X", "x", "epochs", "data", "signals"),
    "y": ("y", "Y", "labels", "label"),
    "subject_id": ("subject_id", "subject_ids", "groups", "group", "participant_id", "participant_ids"),
    "channels": ("channels", "channel_names", "ch_names"),
    "sfreq": ("sfreq", "sampling_rate", "fs"),
}

def pick(files, aliases):
    for name in aliases:
        if name in files:
            return files[name]
    return None

def scalar(v):
    if v is None:
        return None
    a = np.asarray(v)
    if a.size == 1:
        return a.reshape(-1)[0].item()
    return str(v)

def audit(path: Path):
    print("\n" + "=" * 72)
    print(f"FILE: {path}")
    if not path.exists():
        print("ERROR: file not found")
        return False
    try:
        with np.load(path, allow_pickle=True) as z:
            keys = list(z.files)
            print("Keys:", keys)
            X = pick(z, ALIASES["X"])
            y = pick(z, ALIASES["y"])
            sid = pick(z, ALIASES["subject_id"])
            ch = pick(z, ALIASES["channels"])
            sf = pick(z, ALIASES["sfreq"])
            ok = True
            if X is None:
                print("MISSING: epoch array (expected X/epochs/data)")
                return False
            X = np.asarray(X)
            print("X shape:", X.shape, "dtype:", X.dtype)
            if X.ndim != 3:
                print("ERROR: X must be 3D: (epochs, channels, samples)")
                ok = False
            n = X.shape[0] if X.ndim else 0
            if y is None:
                print("MISSING: labels y")
                ok = False
            else:
                y = np.asarray(y).reshape(-1)
                print("y shape:", y.shape, "unique labels:", np.unique(y, return_counts=True))
                if len(y) != n:
                    print("ERROR: label count does not match epoch count")
                    ok = False
                if np.any(y < 0):
                    print("WARNING: negative/unknown labels present; supervised training is blocked")
                    ok = False
            if sid is None:
                print("MISSING: subject IDs (required for subject-independent validation)")
                ok = False
            else:
                sid = np.asarray(sid).reshape(-1)
                missing = np.array([v is None or str(v).strip().lower() in ("", "nan", "none") for v in sid])
                print("subject_id shape:", sid.shape, "unique participants:", len(np.unique(sid)), "missing:", int(missing.sum()))
                if len(sid) != n or missing.any():
                    print("ERROR: subject IDs must be present for every epoch")
                    ok = False
            if ch is None:
                print("MISSING: channel names (verify channel order manually)")
            else:
                ch = np.asarray(ch).astype(str).reshape(-1)
                print("channels:", ch.tolist())
                if X.ndim == 3 and len(ch) != X.shape[1]:
                    print("ERROR: channel-name count does not match X channel dimension")
                    ok = False
            print("sfreq:", scalar(sf) if sf is not None else "MISSING")
            if not np.isfinite(X).all():
                print("WARNING: X contains NaN/Inf values")
                ok = False
            print("RESULT:", "READY FOR PIPELINE COMPATIBILITY CHECK" if ok else "NOT READY — fix metadata/data issues first")
            return ok
    except Exception as e:
        print("ERROR reading file:", repr(e))
        return False

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", nargs="+", help="Paths to .npz EEG datasets")
    args = p.parse_args()
    results = [audit(Path(f).expanduser()) for f in args.files]
    print("\nOVERALL:", "ALL FILES PASS BASIC AUDIT" if all(results) else "ONE OR MORE FILES NEED ATTENTION")
    raise SystemExit(0 if all(results) else 2)

if __name__ == "__main__":
    main()