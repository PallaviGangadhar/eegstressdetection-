#!/usr/bin/env python3
"""Build an unlabeled window NPZ from the in-project OWN_DATA XDF recordings.

The WS-KAN-EEGNet checkpoint expects 5 channels at 128 Hz with 512 samples per
window. The Mitsar recordings in datasets/OWN_DATA/Data provide 20 channels at
250 Hz with no channel labels, so this script selects the first 5 EEG channels
and resamples 250 -> 128 Hz.

Channel mapping is therefore approximate: the produced predictions are raw
model outputs on compatible-shaped data, NOT calibrated stress measurements.
"""
from pathlib import Path

import numpy as np
import pyxdf
from scipy.signal import butter, resample_poly, sosfiltfilt

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "datasets" / "OWN_DATA" / "Data"
OUT_PATH = ROOT / "datasets" / "OWN_DATA" / "own_windows.npz"

SOURCE_SR = 250
TARGET_SR = 128
N_CHANNELS = 5
N_SAMPLES = 512  # 4 s window at 128 Hz


def load_eeg(path: Path) -> np.ndarray:
    streams, _ = pyxdf.load_xdf(str(path))
    for stream in streams:
        info = stream.get("info", {})
        name = str(info.get("name", [""])[0])
        stype = str(info.get("type", [""])[0])
        if stype.upper() == "EEG" or "mitsar" in name.lower():
            return np.asarray(stream["time_series"], dtype=np.float64)
    raise ValueError(f"No EEG stream found in {path.name}")


def preprocess(raw: np.ndarray) -> np.ndarray:
    data = raw[:, :N_CHANNELS]
    sos = butter(4, [1.0, 40.0], btype="bandpass", fs=SOURCE_SR, output="sos")
    data = sosfiltfilt(sos, data, axis=0)
    return resample_poly(data, TARGET_SR, SOURCE_SR, axis=0)


def main() -> None:
    files = sorted(DATA_DIR.glob("*.xdf"))
    if not files:
        raise SystemExit(f"No XDF files found in {DATA_DIR}")

    all_windows, all_groups = [], []
    for path in files:
        try:
            eeg = preprocess(load_eeg(path))
        except Exception as exc:  # skip unreadable/odd recordings, keep going
            print(f"skip {path.name}: {exc}")
            continue

        n_windows = eeg.shape[0] // N_SAMPLES
        if n_windows == 0:
            print(f"skip {path.name}: too short")
            continue

        trimmed = eeg[: n_windows * N_SAMPLES]
        windows = trimmed.reshape(n_windows, N_SAMPLES, N_CHANNELS).transpose(0, 2, 1)
        all_windows.append(windows.astype(np.float32))
        all_groups.extend([path.stem] * n_windows)
        print(f"{path.stem}: {n_windows} windows")

    if not all_windows:
        raise SystemExit("No windows were produced.")

    X = np.concatenate(all_windows, axis=0)
    groups = np.asarray(all_groups)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_PATH, X=X, groups=groups)
    print(f"\nSaved {OUT_PATH}")
    print(f"X shape: {X.shape} | groups: {len(np.unique(groups))} recordings")


if __name__ == "__main__":
    main()
