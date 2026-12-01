import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from config import OUTPUT_DIR, CHECKPOINT, CLASS_NAMES
from preprocessing.segments import validate_windows

def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["evaluate", "predict"], required=True)
    parser.add_argument("--data", required=True, help="NPZ containing X, and y/groups for evaluation")
    parser.add_argument("--checkpoint", default=str(CHECKPOINT))
    args = parser.parse_args()

    data = np.load(args.data, allow_pickle=True)
    if "X" not in data:
        raise ValueError("NPZ must contain X.")
    X = data["X"]

    if args.mode == "evaluate":
        if not {"y", "groups"}.issubset(data.files):
            raise ValueError("Evaluation requires y and groups arrays.")
        X, y, groups = validate_windows(X, data["y"], data["groups"])
        if len(np.unique(groups)) < 2:
            raise ValueError("LOSO requires at least two distinct subjects.")

        from evaluation.loso import run_loso
        device = get_device()
        print("Device:", device)
        metrics, rows = run_loso(X, y, groups, device=str(device))
        pd.DataFrame(rows).to_csv(OUTPUT_DIR / "loso_predictions.csv", index=False)
        with open(OUTPUT_DIR / "evaluation_metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        print(json.dumps(metrics, indent=2))
        print("Saved LOSO results to", OUTPUT_DIR)

    else:
        X, _, groups = validate_windows(X, groups=data["groups"] if "groups" in data else None)
        from models.model_adapter import load_model
        device = get_device()
        model = load_model(args.checkpoint, device)
        results = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(X), 64):
                xb = torch.as_tensor(X[i:i+64], dtype=torch.float32, device=device)
                logits = model(xb)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                for j, p in enumerate(probs):
                    idx = i + j
                    results.append({
                        "window": idx,
                        "subject": str(groups[idx]) if groups is not None else "",
                        "prediction": CLASS_NAMES[int(np.argmax(p))],
                        "non_stressed_probability_percent": float(p[0] * 100),
                        "stressed_probability_percent": float(p[1] * 100)
                    })
        out = OUTPUT_DIR / "participant_window_predictions.csv"
        pd.DataFrame(results).to_csv(out, index=False)
        print(pd.DataFrame(results).head(10).to_string(index=False))
        print("Saved predictions to", out)
        print("Note: probabilities are model outputs, not calibrated stress measurements.")

if __name__ == "__main__":
    main()
