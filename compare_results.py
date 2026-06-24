"""
Coloured-noise experiment — results aggregator.
================================================
Produces the comparison the experiment is about:

  (A) ZERO-SHOT  : the existing white-noise-trained v3 model
                   (runs/dualnet_v3/best_model.pth) applied to each coloured
                   dataset's held-out val split — does it survive realistic
                   ocean noise it was never trained on?
  (B) RETRAINED  : a fresh model trained on each coloured dataset, evaluated
                   on its own val split — is the task still learnable under
                   coloured noise?

Outputs (experiment_colored/):
  noise_spectra.png        PSD of WGN vs ocean_deep vs ocean_shallow
  metrics_comparison.png   bar chart of zero-shot vs retrained metrics
  results.csv              all numbers
  (summary printed to stdout)
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import welch
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, roc_auc_score,
                             precision_recall_fscore_support)

import sonar_simulator as S
from train_sonar_model import (TrainConfig, SonarDualDataset, DualBranchNet,
                               make_loaders, collect_predictions, pick_device)

HERE   = Path(__file__).resolve().parent
OUT    = HERE / "experiment_colored"
DEVICE = pick_device()

DATASETS = {
    "white_ctrl":    "ds_white_ctrl",
    "ocean_deep":    "ds_ocean_deep",
    "ocean_shallow": "ds_ocean_shallow",
}
RETRAIN_RUN = {                      # retrained model dirs (if present)
    "ocean_deep":    "runs/dualnet_deep",
    "ocean_shallow": "runs/dualnet_shallow",
    "white_ctrl":    "runs/dualnet_white",
}
V3_CKPT = HERE / "runs/dualnet_v3/best_model.pth"


def _metrics(y_true, y_prob, thr=0.5):
    y_pred = (y_prob >= thr).astype(int)
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = float("nan")
    return dict(acc=acc, precision=p, recall=r, f1=f1, auc=auc)


def _val_loader(dataset_dir: Path):
    cfg = TrainConfig(dataset_dir=dataset_dir, random_seed=42, val_fraction=0.20,
                      batch_size=32)
    ds = SonarDualDataset(cfg.dataset_dir, cfg.labels_csv)
    _, val_loader, _, _ = make_loaders(ds, cfg)
    return val_loader


def _load_model(ckpt_path: Path):
    model = DualBranchNet(dropout=0.30).to(DEVICE)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


# ----------------------------------------------------------------------------
def noise_spectrum_figure():
    rng = np.random.default_rng(0)
    fs, shape = 16000, (8, 16000 * 3)
    fig, ax = plt.subplots(figsize=(9, 5.5), layout="constrained")
    colors = {"WGN": "gray", "ocean_deep": "navy", "ocean_shallow": "darkorange"}
    labels = {"WGN": "WGN (white) — flat",
              "ocean_deep": "ocean_deep (Wenz/Knudsen, ~-17 dB/dec)",
              "ocean_shallow": "ocean_shallow (coastal, ~-12 dB/dec)"}
    for name in ["WGN", "ocean_deep", "ocean_shallow"]:
        x = S.NOISE_GENERATORS[name](rng, shape)
        f, p = welch(x[0], fs=fs, nperseg=1024, noverlap=768)
        pdb = 10 * np.log10(p + 1e-20)
        pdb -= pdb[(f >= 900) & (f <= 1100)].mean()   # normalise at 1 kHz
        ax.semilogx(f[1:], pdb[1:], color=colors[name], lw=2, label=labels[name])
    ax.set_xlabel("Frequency [Hz]"); ax.set_ylabel("Relative PSD [dB] (0 dB @ 1 kHz)")
    ax.set_title("Ambient-noise spectra — white vs ocean-ambient (Wenz/Knudsen)")
    ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=9)
    ax.set_xlim(20, 8000)
    out = OUT / "noise_spectra.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  wrote {out}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"device: {DEVICE}\noutput: {OUT}\n")
    noise_spectrum_figure()

    rows = []

    # ---- (A) ZERO-SHOT: v3 model on each coloured val split ----
    print("\n=== ZERO-SHOT: white-noise-trained v3 model on coloured val splits ===")
    v3, v3meta = _load_model(V3_CKPT)
    print(f"v3 ckpt epoch {v3meta['epoch']} (val_acc {v3meta['val_acc']:.3f})")
    for tag, dname in DATASETS.items():
        dpath = HERE / dname
        if not (dpath / "labels.csv").exists():
            print(f"  [skip] {tag}: {dname} not generated yet"); continue
        y_true, y_prob, _ = collect_predictions(v3, _val_loader(dpath), DEVICE)
        m = _metrics(y_true, y_prob)
        m.update(mode="zero_shot_v3", noise=tag, n=len(y_true))
        rows.append(m)
        print(f"  {tag:14s} n={len(y_true):4d}  Acc={m['acc']:.3f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} F1={m['f1']:.3f} AUC={m['auc']:.3f}")

    # ---- (B) RETRAINED: fresh model per coloured dataset ----
    print("\n=== RETRAINED: fresh model trained on each dataset, own val split ===")
    for tag, dname in DATASETS.items():
        run = HERE / RETRAIN_RUN.get(tag, "")
        ckpt = run / "best_model.pth"
        dpath = HERE / dname
        if not ckpt.exists() or not (dpath / "labels.csv").exists():
            print(f"  [skip] {tag}: retrained model not present"); continue
        model, meta = _load_model(ckpt)
        y_true, y_prob, _ = collect_predictions(model, _val_loader(dpath), DEVICE)
        m = _metrics(y_true, y_prob)
        m.update(mode="retrained", noise=tag, n=len(y_true))
        rows.append(m)
        print(f"  {tag:14s} n={len(y_true):4d}  Acc={m['acc']:.3f} P={m['precision']:.3f} "
              f"R={m['recall']:.3f} F1={m['f1']:.3f} AUC={m['auc']:.3f} "
              f"(best epoch {meta['epoch']})")

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "results.csv", index=False)
    print(f"\n  wrote {OUT/'results.csv'}")

    # ---- comparison bar chart ----
    if len(df):
        _bar_figure(df)
    return df


def _bar_figure(df: pd.DataFrame):
    noises = ["white_ctrl", "ocean_deep", "ocean_shallow"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for ax, mode, title in zip(axes,
                               ["zero_shot_v3", "retrained"],
                               ["ZERO-SHOT  (v3 white-noise model)",
                                "RETRAINED  (fresh per dataset)"]):
        sub = df[df["mode"] == mode]
        x = np.arange(len(noises)); w = 0.2
        for j, (met, col) in enumerate(zip(["acc", "precision", "recall", "f1"],
                                           ["#3a78c2", "#5fa05f", "#d6a93b", "#b94c75"])):
            vals = [float(sub[sub.noise == nz][met].iloc[0]) if len(sub[sub.noise == nz]) else 0
                    for nz in noises]
            ax.bar(x + (j - 1.5) * w, vals, w, label=met, color=col,
                   edgecolor="black", linewidth=0.5)
            for xi, v in zip(x, vals):
                if v: ax.text(xi + (j-1.5)*w, v + 0.01, f"{v:.2f}",
                              ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x); ax.set_xticklabels(noises); ax.set_ylim(0, 1.12)
        ax.set_title(title); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    fig.suptitle("Coloured-noise experiment — model performance by ambient-noise type")
    out = OUT / "metrics_comparison.png"
    fig.savefig(out, dpi=150); plt.close(fig)
    print(f"  wrote {out}")


if __name__ == "__main__":
    main()
