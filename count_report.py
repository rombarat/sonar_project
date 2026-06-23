"""
Vessel-counting experiment — results aggregator (read-only, no training).
=========================================================================
Loads the two trained CountNet checkpoints, re-evaluates them on their own
held-out val splits, and writes a clean combined report:

  experiment_counting/count_confusion.png   side-by-side 3×3 confusion matrices
  experiment_counting/results.csv           per-count + overall + 1-vs-≥2 numbers

It reconstructs the exact split train_count.py used (stratified, seed 42), so the
numbers match the training-time report.
"""
from __future__ import annotations
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

from train_count import CountDataset, CountNet, COUNTS, N_CLASSES
from train_sonar_model import pick_device

HERE   = Path(__file__).resolve().parent
OUT    = HERE / "experiment_counting"
DEVICE = pick_device()

RUNS = [("ocean_deep",  "dsc_ocean_deep",  "runs/count_deep"),
        ("white_ctrl",  "dsc_white_ctrl",  "runs/count_white")]


def evaluate(dname, run):
    ds  = CountDataset(HERE / dname)
    cls = ds.classes
    idx = np.arange(len(ds))
    _, va = train_test_split(idx, test_size=0.20, random_state=42, stratify=cls)
    vl  = DataLoader(Subset(ds, va), batch_size=32, shuffle=False)

    model = CountNet().to(DEVICE)
    ck = torch.load(HERE / run / "best_model.pth", map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model_state"]); model.eval()

    ys, ps = [], []
    with torch.no_grad():
        for x1, x2, y in vl:
            ps.append(model(x1.to(DEVICE), x2.to(DEVICE)).argmax(1).cpu().numpy())
            ys.append(y.numpy())
    yt = np.concatenate(ys); yp = np.concatenate(ps)
    cm = confusion_matrix(yt, yp, labels=list(range(N_CLASSES)))

    # 1-vs-≥2 collapse (the original binary "any hidden vessel?" question)
    bt = (yt >= 1).astype(int); bp = (yp >= 1).astype(int)
    bin_acc = accuracy_score(bt, bp)

    rows = ds.df.iloc[va].reset_index(drop=True).copy()
    rows["yt"] = yt; rows["yp"] = yp
    return yt, yp, cm, bin_acc, rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device: {DEVICE}\noutput: {OUT}\n")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    recs = []
    labels = [str(c) for c in COUNTS]
    for ax, (tag, dname, run) in zip(axes, RUNS):
        yt, yp, cm, bin_acc, rows = evaluate(dname, run)
        acc = accuracy_score(yt, yp)
        p, r, f1, _ = precision_recall_fscore_support(
            yt, yp, labels=list(range(N_CLASSES)), average=None, zero_division=0)
        print(f"=== {tag} (val n={len(yt)}) ===")
        print(f"  exact-count accuracy = {acc:.3f}   |   1-vs-≥2 accuracy = {bin_acc:.3f}")
        for k in range(N_CLASSES):
            print(f"    {COUNTS[k]} vessel(s): precision={p[k]:.3f} recall={r[k]:.3f} f1={f1[k]:.3f}")
            recs.append(dict(noise=tag, n_vessels=COUNTS[k],
                             precision=p[k], recall=r[k], f1=f1[k],
                             exact_acc=acc, bin_acc_1_vs_2plus=bin_acc))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=labels, yticklabels=labels, ax=ax,
                    annot_kws={"fontsize": 13})
        ax.set_xlabel("Predicted # vessels"); ax.set_ylabel("True # vessels")
        ax.set_title(f"{tag}\nexact={acc:.2f}   1-vs-≥2={bin_acc:.2f}")
        print()

    fig.suptitle("Vessel counting (1 / 2 / 3) at ≤5° — confusion matrices", fontsize=13)
    fig.savefig(OUT / "count_confusion.png", dpi=150); plt.close(fig)
    pd.DataFrame(recs).to_csv(OUT / "results.csv", index=False)
    print(f"wrote {OUT/'count_confusion.png'}")
    print(f"wrote {OUT/'results.csv'}")


if __name__ == "__main__":
    main()
