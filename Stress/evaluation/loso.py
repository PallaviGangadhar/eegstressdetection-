import numpy as np
import torch
from sklearn.model_selection import LeaveOneGroupOut
from .metrics import calculate_metrics
from models.model_adapter import build_model, train_model

def run_loso(X, y, groups, device="cpu"):
    logo = LeaveOneGroupOut()
    all_true, all_pred, rows = [], [], []

    for fold, (train_idx, test_idx) in enumerate(
        logo.split(X, y, groups), start=1
    ):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        if train_groups.intersection(test_groups):
            raise RuntimeError("Subject leakage detected.")

        model = build_model().to(device)
        model = train_model(
            model,
            X[train_idx], y[train_idx],
            device=device
        )
        model.eval()

        with torch.no_grad():
            xb = torch.as_tensor(X[test_idx], dtype=torch.float32, device=device)
            logits = model(xb)
            if isinstance(logits, (tuple, list)):
                logits = logits[0]
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        pred = probs.argmax(axis=1)
        all_true.extend(y[test_idx].tolist())
        all_pred.extend(pred.tolist())

        for local_i, original_i in enumerate(test_idx):
            rows.append({
                "fold": fold,
                "subject": str(groups[original_i]),
                "true_label": int(y[original_i]),
                "predicted_label": int(pred[local_i]),
                "non_stressed_probability": float(probs[local_i, 0]),
                "stressed_probability": float(probs[local_i, 1])
            })
        print(f"Completed fold {fold}/{logo.get_n_splits(groups=groups)}")

    return calculate_metrics(all_true, all_pred), rows
