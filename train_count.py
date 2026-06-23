"""
Vessel-COUNTING classifier (1 / 2 / 3 vessels) — multi-class extension.
=======================================================================
Where train_sonar_model.py answers a binary question (is a quiet vessel present
or not?), this trains a 3-way classifier that reports HOW MANY vessels the array
sees: 1, 2, or 3. It reuses the same dual-branch CNN feature extractors and the
same fixed-range dB normalization; only the head (→ K logits) and the loss
(CrossEntropy) change.

Usage:  python train_count.py <dataset_dir> <out_dir> [epochs]
"""
from __future__ import annotations
import sys, math, time
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

from train_sonar_model import (Branch1D, Branch2D, log_minmax_fixed, pick_device)

HERE      = Path(__file__).resolve().parent
COUNTS    = [1, 2, 3]                       # class k -> COUNTS[k] vessels
N_CLASSES = len(COUNTS)


# ----------------------------- dataset --------------------------------------

class CountDataset(Dataset):
    """Returns (psd_1d (1,F), psd_2d (1,A,F), class_label) where the label is the
    index of num_targets in COUNTS (1->0, 2->1, 3->2)."""
    def __init__(self, dataset_dir, labels_csv="labels.csv"):
        self.root = Path(dataset_dir)
        df = pd.read_csv(self.root / labels_csv)
        cls_map = {c: i for i, c in enumerate(COUNTS)}
        df = df[df["num_targets"].isin(COUNTS)].reset_index(drop=True)
        df["cls"] = df["num_targets"].astype(int).map(cls_map).astype(np.int64)
        self.df = df
        with np.load(self.root / df.iloc[0]["psd_path"]) as z0:
            self.f_bins   = int(z0["psd_1d"].shape[0])
            self.n_angles = int(z0["psd_2d"].shape[0])

    def __len__(self):
        return len(self.df)

    @property
    def classes(self):
        return self.df["cls"].to_numpy()

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        with np.load(self.root / row["psd_path"]) as z:
            x1 = torch.from_numpy(log_minmax_fixed(z["psd_1d"])).unsqueeze(0)
            x2 = torch.from_numpy(log_minmax_fixed(z["psd_2d"])).unsqueeze(0)
        x1 = torch.clamp(x1, 0.0, 1.0); x2 = torch.clamp(x2, 0.0, 1.0)
        return x1, x2, torch.tensor(int(row["cls"]), dtype=torch.long)


# ----------------------------- model ----------------------------------------

class CountNet(nn.Module):
    """Dual-branch CNN with a K-way softmax head (CrossEntropyLoss)."""
    def __init__(self, n_classes=N_CLASSES, dropout=0.3):
        super().__init__()
        self.branch_1d = Branch1D()
        self.branch_2d = Branch2D()
        fused = self.branch_1d.out_features + self.branch_2d.out_features
        self.head = nn.Sequential(
            nn.Linear(fused, 256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, 64),    nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(64, n_classes),
        )

    def forward(self, x1, x2):
        f1 = self.branch_1d(x1); f2 = self.branch_2d(x2)
        return self.head(torch.cat([f1, f2], dim=1))     # (B, K) logits


# ----------------------------- train / eval ---------------------------------

def run_epoch(model, loader, crit, device, opt=None, grad_clip=1.0):
    train = opt is not None
    model.train(train)
    tot_loss = tot_n = correct = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x1, x2, y in loader:
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            logits = model(x1, x2); loss = crit(logits, y)
            if train:
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip); opt.step()
            bs = y.size(0); tot_loss += loss.item()*bs; tot_n += bs
            correct += (logits.argmax(1) == y).sum().item()
    return tot_loss/tot_n, correct/tot_n


def main():
    dataset_dir = HERE / sys.argv[1]
    out_dir     = HERE / sys.argv[2]
    epochs      = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()

    ds = CountDataset(dataset_dir)
    cls = ds.classes
    dist = {COUNTS[k]: int((cls == k).sum()) for k in range(N_CLASSES)}
    print(f"[count] device={device} dataset={dataset_dir.name} n={len(ds)} dist(vessels)={dist}",
          flush=True)

    idx = np.arange(len(ds))
    tr_idx, va_idx = train_test_split(idx, test_size=0.20, random_state=42, stratify=cls)
    tl = DataLoader(Subset(ds, tr_idx), batch_size=32, shuffle=True)
    vl = DataLoader(Subset(ds, va_idx), batch_size=32, shuffle=False)

    model = CountNet().to(device)
    # class-weighted loss to counter the (1,2,3) imbalance
    counts = np.array([ (cls[tr_idx]==k).sum() for k in range(N_CLASSES) ], dtype=np.float64)
    w = torch.tensor((counts.sum()/(N_CLASSES*np.maximum(counts,1))), dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt  = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    best = math.inf; ckpt = out_dir / "best_model.pth"
    hist = {"tl":[], "ta":[], "vl":[], "va":[]}
    for ep in range(1, epochs+1):
        t0=time.perf_counter()
        tl_, ta_ = run_epoch(model, tl, crit, device, opt)
        vl_, va_ = run_epoch(model, vl, crit, device)
        sched.step(vl_)
        for k,v in zip(hist, [tl_,ta_,vl_,va_]): hist[k].append(v)
        if vl_ < best:
            best = vl_; torch.save({"epoch":ep,"model_state":model.state_dict(),
                                    "val_loss":vl_,"val_acc":va_,"counts":COUNTS}, ckpt)
            flag="  *best*"
        else: flag=""
        print(f"epoch {ep:3d}/{epochs} | train loss {tl_:.4f} acc {ta_:.3f} | "
              f"val loss {vl_:.4f} acc {va_:.3f} | {time.perf_counter()-t0:4.1f}s{flag}", flush=True)

    # ---- final report: confusion matrix + per-count metrics ----
    best_ck = torch.load(ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model_state"]); model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x1,x2,y in vl:
            ps.append(model(x1.to(device), x2.to(device)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    yt = np.concatenate(ys); yp = np.concatenate(ps)
    acc = accuracy_score(yt, yp)
    cm  = confusion_matrix(yt, yp, labels=list(range(N_CLASSES)))
    p,r,f1,_ = precision_recall_fscore_support(yt, yp, labels=list(range(N_CLASSES)),
                                               average=None, zero_division=0)
    print(f"\n=== {dataset_dir.name} — counting report (val n={len(yt)}) ===")
    print(f"overall accuracy = {acc:.3f}   (best epoch {best_ck['epoch']})")
    for k in range(N_CLASSES):
        print(f"  {COUNTS[k]} vessel(s): precision={p[k]:.3f} recall={r[k]:.3f} f1={f1[k]:.3f}")
    labels = [f"{c}" for c in COUNTS]
    fig, ax = plt.subplots(figsize=(5.5,4.8), layout="constrained")
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted # vessels"); ax.set_ylabel("True # vessels")
    ax.set_title(f"Vessel-count confusion — {dataset_dir.name}\nacc={acc:.3f}")
    fig.savefig(out_dir / "count_confusion.png", dpi=140); plt.close(fig)
    print(f"  saved {out_dir/'count_confusion.png'}")
    print(f"[count DONE] {dataset_dir.name}", flush=True)


if __name__ == "__main__":
    main()
