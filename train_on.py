"""
Parametrized trainer for the coloured-noise experiment.
Usage:  python train_on.py <dataset_dir> <out_dir> [epochs]

Trains a FRESH DualBranchNet on the given dataset using the exact v3 training
recipe (AdamW lr 1e-3, wd 1e-4, BCEWithLogits, ReduceLROnPlateau, grad-clip 1.0,
stratified 80/20 split, seed 42) and saves the best checkpoint + history/cm PNGs.
"""
from __future__ import annotations
import sys
from pathlib import Path
import torch

from train_sonar_model import (TrainConfig, SonarDualDataset, DualBranchNet,
                               make_loaders, fit, plot_history, final_report,
                               pick_device)

HERE = Path(__file__).resolve().parent


def main():
    dataset_dir = HERE / sys.argv[1]
    out_dir     = HERE / sys.argv[2]
    epochs      = int(sys.argv[3]) if len(sys.argv) > 3 else 30

    cfg = TrainConfig(
        dataset_dir = dataset_dir,
        epochs      = epochs,
        batch_size  = 32,
        lr          = 1e-3,
        dropout     = 0.30,
        random_seed = 42,
        out_dir     = out_dir,
    )
    device = pick_device()
    print(f"[train] device={device}  dataset={dataset_dir.name}  out={out_dir.name}",
          flush=True)

    ds = SonarDualDataset(cfg.dataset_dir, cfg.labels_csv)
    pos = int((ds.labels == 1).sum()); neg = int((ds.labels == 0).sum())
    print(f"[train] samples={len(ds)} pos={pos} neg={neg}  "
          f"psd_1d={ds.f_bins} psd_2d=({ds.n_angles},{ds.f_bins})", flush=True)

    train_loader, val_loader, tr_idx, va_idx = make_loaders(ds, cfg)
    model = DualBranchNet(dropout=cfg.dropout).to(device)
    history = fit(model, train_loader, val_loader, cfg, device)
    plot_history(history, cfg.out_dir)

    best = torch.load(cfg.out_dir / cfg.checkpoint_name,
                      map_location=device, weights_only=False)
    model.load_state_dict(best["model_state"])
    print(f"[train] best epoch {best['epoch']} val_loss={best['val_loss']:.4f}",
          flush=True)
    final_report(model, val_loader, device, cfg.out_dir)
    print(f"[train DONE] {dataset_dir.name}", flush=True)


if __name__ == "__main__":
    main()
