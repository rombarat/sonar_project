"""
Difficulty-breakdown / honesty check for the coloured-noise experiment.
=======================================================================
Raw accuracy can hide a model that solves an easy proxy instead of the real
masking problem. This script breaks the RETRAINED models' recall down by the
two physical difficulty knobs — angular separation and SIR — on each dataset's
held-out val split.

A model that genuinely resolves a quiet vessel buried in sidelobes should do
WORSE as separation shrinks and SIR grows (harder masking). A model exploiting a
spectral shortcut shows ~flat / inverted behaviour (high recall in the hardest
corner). The original v3 (real recordings) had T1 recall ≈ 0.885, monotonically
decreasing with SIR — that is the reference "honest" shape.
"""
from __future__ import annotations
import sys
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd
import torch

from train_sonar_model import (TrainConfig, SonarDualDataset, DualBranchNet,
                               make_loaders, collect_predictions, pick_device)

HERE = Path(__file__).resolve().parent
DEV  = pick_device()

RUNS = [("white_ctrl",    "ds_white_ctrl",    "runs/dualnet_white"),
        ("ocean_deep",    "ds_ocean_deep",    "runs/dualnet_deep"),
        ("ocean_shallow", "ds_ocean_shallow", "runs/dualnet_shallow")]


def eval_one(tag, dname, run):
    dpath = HERE / dname
    ckpt  = HERE / run / "best_model.pth"
    if not (dpath / "labels.csv").exists() or not ckpt.exists():
        print(f"[skip] {tag}: data or checkpoint missing"); return None

    cfg = TrainConfig(dataset_dir=dpath, random_seed=42, val_fraction=0.20, batch_size=32)
    ds  = SonarDualDataset(cfg.dataset_dir, cfg.labels_csv)
    _, vl, _, vidx = make_loaders(ds, cfg)
    m = DualBranchNet(dropout=0.30).to(DEV)
    ck = torch.load(ckpt, map_location=DEV, weights_only=False)
    m.load_state_dict(ck["model_state"]); m.eval()

    yt, yp, _ = collect_predictions(m, vl, DEV)
    pr = (yp >= 0.5).astype(int)
    v  = ds.df.iloc[vidx].reset_index(drop=True).copy()
    v["yt"] = yt; v["pred"] = pr; v["correct"] = (yt == pr).astype(int)
    acc = v.correct.mean()

    pos = v[v.num_targets == 2].copy()
    pos["sep"] = (pos.target_1_angle_deg - pos.target_0_angle_deg).abs()

    print(f"\n=== {tag}  (val n={len(v)}, best epoch {ck['epoch']})  overall acc={acc:.3f} ===")

    # recall by SIR bin (the T1 shape)
    bins = [15, 19, 23, 27, 31, 35]
    pos["sir_bin"] = pd.cut(pos.target_1_sir_db, bins=bins, include_lowest=True)
    print("  recall by SIR bin (harder → right):")
    for b, g in pos.groupby("sir_bin", observed=True):
        if len(g):
            print(f"    SIR {str(b):14s} n={len(g):2d}  recall={g.pred.mean():.3f}")
    t1 = pos[pos.target_1_sir_db >= 23]
    print(f"  T1 recall (SIR>=23): n={len(t1):2d}  recall={t1.pred.mean():.3f}"
          f"   [original v3 ref ≈ 0.885]")

    # recall by separation
    tight = pos[pos.sep <= 1.5]; wide = pos[pos.sep > 1.5]
    print(f"  by separation:  tight<=1.5° n={len(tight):2d} recall={tight.pred.mean():.3f}"
          f"   |  wide>1.5° n={len(wide):2d} recall={wide.pred.mean():.3f}")
    worst = pos[(pos.sep <= 1.5) & (pos.target_1_sir_db >= 27)]
    print(f"  HARDEST corner (tight & high-SIR): n={len(worst):2d} "
          f"recall={worst.pred.mean():.3f}   (should be the LOWEST)")
    return dict(tag=tag, acc=acc, t1_recall=t1.pred.mean(),
                hardest=worst.pred.mean() if len(worst) else float("nan"))


def main():
    print(f"device: {DEV}")
    rows = [r for r in (eval_one(*x) for x in RUNS) if r]
    if rows:
        print("\n=== summary ===")
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
