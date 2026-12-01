# EEG Stress Detection Project — starter package

This package provides a structured evaluation/inference scaffold for your existing
WS-KAN-EEGNet model. It does **not** invent your architecture, checkpoint format,
dataset labels, or accuracy. Those must match your original training code.

## Important research limitation
Your own dataset currently contains horror-video recordings only. Unless you also
have valid non-stressed examples and independently defined stress labels, you
cannot calculate supervised stress-classification accuracy on those recordings.
You can run model inference if the checkpoint is compatible, but the output is a
model prediction/probability, not a measured psychological stress percentage.

Fear during horror-video exposure is not automatically equivalent to stress.

## 1. Environment
Use the same virtual environment that was used to train the checkpoint, if possible.
Install dependencies:

```bash
python -m pip install torch numpy scipy pandas scikit-learn pyxdf
```

Do not upgrade/downgrade NumPy blindly inside an environment containing other
research packages. Check first:

```bash
python -m pip check
```

## 2. Required data format for evaluation
The evaluation runner expects a compressed NPZ file with:
- `X`: float array shaped `(n_windows, n_channels, n_samples)`
- `y`: integer labels shaped `(n_windows,)`, using 0=Non-Stressed, 1=Stressed
- `groups`: participant/subject IDs shaped `(n_windows,)`

Every window from one participant must have the same group ID. Do not split
windows from one participant across train and test folds.

Create one NPZ per dataset after applying the exact same preprocessing used in
training. Do not combine datasets until channel definitions, sampling rates,
units, segment length, labels and preprocessing have been checked.

Example:
```python
import numpy as np
np.savez_compressed(
    "datasets/OWN_DATA/own_labeled_windows.npz",
    X=X, y=y, groups=participant_ids
)
```

## 3. Connect your real model
Open `models/model_adapter.py`. Replace the explicit placeholder with:
1. Import of your actual model class from your existing source file.
2. The exact constructor arguments used during training.
3. Correct checkpoint loading logic.
4. The correct input tensor shape and output logits format.

The adapter intentionally raises an error until this is done. A guessed model
architecture would not load your trained checkpoint reliably.

The model must return logits shaped `(batch_size, 2)` in class order:
`[Non-Stressed, Stressed]`. If your class order differs, change `CLASS_NAMES`
in `config.py` and verify it against training.

## 4. Run LOSO evaluation
```bash
python run_project.py --mode evaluate --data datasets/OWN_DATA/own_labeled_windows.npz
```
The script reports pooled out-of-fold accuracy, precision, recall, F1, confusion
matrix, and per-window predictions. It trains a fresh model per fold, so it
requires the model adapter to expose `build_model()` and `train_model()`.

**No participant-level supervised accuracy is valid without ground-truth labels.**

## 5. Run inference on unlabeled horror-only windows
Once the adapter is connected:
```bash
python run_project.py --mode predict --data datasets/OWN_DATA/horror_windows.npz
```
The NPZ must contain `X`; `groups` is optional. It writes predicted class and
model stress-class probability. Probability is not necessarily calibrated.

## 6. XDF inspection
```bash
python inspect_xdf.py path/to/recording.xdf
```
This reports streams, channel labels, nominal sampling rates and data shapes.
It does not silently guess channel mapping or labels.

## 7. Before claiming cross-dataset testing
Only perform train-on-A/test-on-B when:
- class meanings are genuinely equivalent;
- channel mapping is defensible;
- sampling rates and units are harmonized;
- preprocessing is identical;
- test subjects are not used for training or tuning.
If these conditions fail, report separate within-dataset experiments instead.
