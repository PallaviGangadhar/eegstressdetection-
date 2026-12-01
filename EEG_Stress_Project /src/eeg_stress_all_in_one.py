#!/usr/bin/env python3
"""
EEG STRESS PROJECT - ONE-FILE RUNNER

1) Loads NPZ datasets (or extracts the public epochs ZIP).
2) Validates X, y, subject_id, channels, sampling rate and labels.
3) Runs participant-wise LOSO CNN-LSTM on each dataset that is ready.
4) Saves per-subject metrics, pooled metrics and confusion matrix.

Label contract required by this script: 0=relaxation, 1=stress.
It does not guess labels or participant IDs.
Model: CNN-LSTM baseline (not WS-KAN-EEGNet).
"""

import argparse, csv, json, zipfile
from pathlib import Path
import numpy as np

def load_npz(path, name, expected_channels=None, expected_sfreq=None):
    path = Path(path)
    if path.suffix.lower() == ".zip":
        extract_dir = path.parent / (path.stem + "_extracted")
        extract_dir.mkdir(exist_ok=True)
        with zipfile.ZipFile(path) as z:
            candidates = [n for n in z.namelist()
                          if n.lower().endswith(".npz")
                          and not n.startswith("__MACOSX/")
                          and not Path(n).name.startswith("._")]
            if len(candidates) != 1:
                raise ValueError(f"{name}: ZIP must contain exactly one NPZ; found {candidates}")
            z.extract(candidates[0], extract_dir)
            path = extract_dir / candidates[0]
    if not path.exists():
        raise FileNotFoundError(f"{name}: not found: {path}")
    with np.load(path, allow_pickle=True) as z:
        missing = {"X", "y", "subject_id"} - set(z.files)
        if missing:
            raise ValueError(f"{name}: missing keys {sorted(missing)}. Found: {z.files}")
        X = np.asarray(z["X"], dtype=np.float32)
        y = np.asarray(z["y"]).reshape(-1)
        sid = np.asarray(z["subject_id"]).astype(str).reshape(-1)
        channels = [str(v) for v in z["channels"].tolist()] if "channels" in z.files else None
        sfreq = float(np.asarray(z["sfreq"]).item()) if "sfreq" in z.files else None

    if X.ndim != 3 or len(X) != len(y) or len(y) != len(sid):
        raise ValueError(f"{name}: incompatible shapes X={X.shape}, y={y.shape}, subject_id={sid.shape}")
    if not np.isfinite(X).all():
        raise ValueError(f"{name}: X contains NaN/Inf")
    if not np.isin(y, [0, 1]).all():
        raise ValueError(f"{name}: labels must be 0/1; found {np.unique(y).tolist()}")
    if np.any(np.isin(sid, ["", "nan", "None", "unknown"])):
        raise ValueError(f"{name}: missing subject IDs")
    if channels is None or len(channels) != X.shape[1]:
        raise ValueError(f"{name}: valid channel names are required")
    if expected_channels is not None and channels != expected_channels:
        raise ValueError(f"{name}: channel order mismatch: {channels} vs {expected_channels}")
    if sfreq is None:
        raise ValueError(f"{name}: sfreq key is required")
    if expected_sfreq is not None and not np.isclose(sfreq, expected_sfreq):
        raise ValueError(f"{name}: sampling rate mismatch: {sfreq} vs {expected_sfreq}")
    if len(np.unique(sid)) < 3:
        raise ValueError(f"{name}: at least 3 unique subjects required for LOSO")
    return X, y.astype(np.int64), sid, channels, sfreq

def train_loso(name, data, outdir, epochs=5, batch_size=128, lr=1e-3, max_folds=0,
               device_name="auto", shard_index=0, shard_count=1):
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset
        from sklearn.model_selection import LeaveOneGroupOut
        from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
    except Exception as e:
        raise RuntimeError(f"Install dependencies in active Python: python -m pip install torch scikit-learn. Detail: {e}")

    X, y, groups, channels, sfreq = data
    torch.manual_seed(42)
    np.random.seed(42)
    if device_name == "auto":
        device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        device = torch.device(device_name)
    class Net(nn.Module):
        def __init__(self, c):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(c,32,7,padding=3), nn.BatchNorm1d(32), nn.ELU(), nn.MaxPool1d(2),
                nn.Conv1d(32,64,5,padding=2), nn.BatchNorm1d(64), nn.ELU(), nn.MaxPool1d(2),
                nn.Dropout(.25))
            self.lstm = nn.LSTM(64,64,batch_first=True,bidirectional=True)
            self.head = nn.Sequential(nn.Linear(128,64),nn.ELU(),nn.Dropout(.3),nn.Linear(64,2))
        def forward(self,x):
            z=self.conv(x).transpose(1,2)
            z,_=self.lstm(z)
            return self.head(z.mean(1))

    outdir.mkdir(parents=True,exist_ok=True)
    logo=LeaveOneGroupOut()
    splits=list(logo.split(X,y,groups))
    if max_folds: splits=splits[:max_folds]
    if shard_count>1:
        splits=splits[shard_index::shard_count]
    rows=[]; truths=[]; preds=[]
    print(f"\n{name}: {X.shape}; subjects={len(np.unique(groups))}; device={device}; folds={len(splits)}; shard={shard_index}/{shard_count}",flush=True)
    for fold,(tr,te) in enumerate(splits,1):
        mu=X[tr].mean(axis=(0,2),keepdims=True)
        sd=X[tr].std(axis=(0,2),keepdims=True); sd[sd<1e-6]=1
        a=np.nan_to_num((X[tr]-mu)/sd); b=np.nan_to_num((X[te]-mu)/sd)
        loader=DataLoader(TensorDataset(torch.from_numpy(a),torch.from_numpy(y[tr])),batch_size=batch_size,shuffle=True)
        model=Net(X.shape[1]).to(device)
        counts=np.bincount(y[tr],minlength=2).astype(np.float32)
        weights=counts.sum()/np.maximum(2*counts,1)
        lossfn=nn.CrossEntropyLoss(weight=torch.tensor(weights,dtype=torch.float32,device=device))
        opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=1e-4)
        model.train()
        for _ in range(epochs):
            for xb,yb in loader:
                xb,yb=xb.to(device),yb.to(device)
                opt.zero_grad(set_to_none=True)
                loss=lossfn(model(xb),yb); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        model.eval(); pred=[]
        with torch.no_grad():
            for i in range(0,len(b),batch_size):
                pred.extend(model(torch.from_numpy(b[i:i+batch_size]).to(device)).argmax(1).cpu().numpy())
        pred=np.asarray(pred); truth=y[te]; cm=confusion_matrix(truth,pred,labels=[0,1])
        row={"fold":fold,"heldout_subject":str(groups[te[0]]),"n_test":len(te),
             "accuracy":accuracy_score(truth,pred),"balanced_accuracy":balanced_accuracy_score(truth,pred),
             "precision_macro":precision_score(truth,pred,average="macro",zero_division=0),
             "recall_macro":recall_score(truth,pred,average="macro",zero_division=0),
             "f1_macro":f1_score(truth,pred,average="macro",zero_division=0),
             "tn":int(cm[0,0]),"fp":int(cm[0,1]),"fn":int(cm[1,0]),"tp":int(cm[1,1])}
        rows.append(row); truths.extend(truth); preds.extend(pred)
        print(f"fold {fold}/{len(splits)} subject={row['heldout_subject']} acc={row['accuracy']:.3f} bal_acc={row['balanced_accuracy']:.3f} f1={row['f1_macro']:.3f}",flush=True)
        del model, loader, opt
        if device.type == "mps":
            torch.mps.empty_cache()
    tag=f"{name.lower()}_loso_folds" + (f"_shard{shard_index}" if shard_count>1 else "")
    with (outdir/f"{tag}.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    if shard_count>1:
        print(f"shard {shard_index}/{shard_count} finished {len(rows)} folds -> {tag}.csv",flush=True)
        return
    cm=confusion_matrix(truths,preds,labels=[0,1])
    summary={"dataset":name,"folds_completed":len(rows),"subjects_in_dataset":len(np.unique(groups)),
      "epochs":len(X),"accuracy_pooled":accuracy_score(truths,preds),
      "balanced_accuracy_pooled":balanced_accuracy_score(truths,preds),
      "precision_macro_pooled":precision_score(truths,preds,average="macro",zero_division=0),
      "recall_macro_pooled":recall_score(truths,preds,average="macro",zero_division=0),
      "f1_macro_pooled":f1_score(truths,preds,average="macro",zero_division=0),
      "confusion_matrix_0_1":cm.tolist(),"channels":channels,"sfreq":sfreq,
      "model":"CNN-LSTM baseline; not WS-KAN-EEGNet"}
    (outdir/f"{name.lower()}_summary.json").write_text(json.dumps(summary,indent=2))
    print("\nSUMMARY",json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--public",required=True,help="Public EEG NPZ or ZIP containing NPZ")
    p.add_argument("--sam40",default=None,help="Optional SAM-40 NPZ")
    p.add_argument("--own",default=None,help="Optional own-data NPZ")
    p.add_argument("--out",default="outputs_all_in_one")
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--batch-size",type=int,default=128)
    p.add_argument("--max-folds",type=int,default=0,help="0=all subjects; set 2 for a smoke test only")
    p.add_argument("--device",choices=["auto","cpu","mps","cuda"],default="auto",help="Compute device")
    p.add_argument("--shard-index",type=int,default=0,help="This worker's shard index (0-based)")
    p.add_argument("--shard-count",type=int,default=1,help="Total parallel workers; each runs folds[shard-index::shard-count]")
    p.add_argument("--label-confirmed",action="store_true",help="Confirm 0=relaxation, 1=stress for each supplied dataset")
    a=p.parse_args()
    if not a.label_confirmed: p.error("Verify label semantics first, then add --label-confirmed.")
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    ready={}
    for name,path in [("PUBLIC",a.public),("SAM40",a.sam40),("OWN",a.own)]:
        if not path: continue
        try:
            d=load_npz(path,name)
            ready[name]=d
            X,y,sid,ch,sf=d
            print(f"PASS {name}: X={X.shape}, labels={dict(zip(*np.unique(y,return_counts=True)))}, subjects={len(np.unique(sid))}, channels={ch}, sfreq={sf}")
        except Exception as e:
            print(f"BLOCKED {name}: {e}")
    if "PUBLIC" in ready:
        train_loso("PUBLIC",ready["PUBLIC"],out,a.epochs,a.batch_size,max_folds=a.max_folds,
                   device_name=a.device,shard_index=a.shard_index,shard_count=a.shard_count)
    else:
        print("\nNO TRAINING RUN: public dataset did not pass validation.")
    if len(ready)<3:
        print("\nNOTE: Full three-dataset combination/cross-dataset testing is not possible until all three NPZ files pass validation.")
    print(f"\nOutput directory: {out.resolve()}")

if __name__=="__main__": main()
