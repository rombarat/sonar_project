"""
Poster-Ready Validation of DualBranchNet v3
==========================================
Self-contained evaluation script.  Produces all figures and tables for the
poster from artifacts already on disk — no retraining, no new datasets.

Inputs (read-only)
    runs/dualnet_v3/best_model.pth     trained checkpoint
    synth_dataset_1k_v3/                v3 training/val dataset
    synth_dataset_1k_hard/              v2 (mid-difficulty)  — robustness probe
    synth_dataset_1k/                   v1 (easy)            — robustness probe

Outputs (runs/dualnet_v3/eval/)
    val_results.csv                    per-sample predictions joined to labels
    pr_roc.png                         Precision-Recall + ROC w/ operating points
    t1_recall_by_sir.png               T1 satisfaction figure
    accuracy_heatmap.png               Recall by (SIR, SNR) bin
    cross_dataset.png                  v1/v2/v3 metric comparison
                                       (stdout dump of misses + false-alarms)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, auc,
                             precision_recall_curve,
                             precision_recall_fscore_support,
                             roc_curve)

from train_sonar_model import (TrainConfig, SonarDualDataset, DualBranchNet,
                               collect_predictions, make_loaders, pick_device)

# Windows cp1252 console safety
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# =============================================================================
# Configuration — these MUST match the v3 training config exactly so the val
# Subset is reconstructed identically (otherwise the sanity gate will fail).
# =============================================================================

V3_DATASET = Path("synth_dataset_1k_v3")
V3_RUN_DIR = Path("runs/dualnet_v3")
V3_CKPT    = V3_RUN_DIR / "best_model.pth"
EVAL_DIR   = V3_RUN_DIR / "eval"

V1_DATASET = Path("synth_dataset_1k")
V2_DATASET = Path("synth_dataset_1k_hard")

DEVICE     = pick_device()


# =============================================================================
# Model loader
# =============================================================================

def load_v3_model() -> DualBranchNet:
    model = DualBranchNet(dropout=0.30).to(DEVICE)
    ckpt = torch.load(V3_CKPT, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"loaded best ckpt: epoch {ckpt['epoch']}  "
          f"val_loss={ckpt['val_loss']:.4f}  val_acc={ckpt['val_acc']:.4f}")
    return model


# =============================================================================
# §1 — Per-sample prediction trace on the v3 validation split
# =============================================================================
#
# val_loader is built with shuffle=False (see train_sonar_model.make_loaders),
# so collect_predictions returns samples in val_idx order.  We rebuild that
# index with the same TrainConfig seeds the trainer used and join the
# predictions back onto labels.csv via ds.df.iloc[val_idx].

def section_1_trace(model: DualBranchNet) -> pd.DataFrame:
    print("\n=== §1 — Per-sample prediction trace =================================")
    cfg = TrainConfig(
        dataset_dir  = V3_DATASET,
        random_seed  = 42,
        val_fraction = 0.20,
        batch_size   = 32,
        out_dir      = V3_RUN_DIR,
    )
    ds = SonarDualDataset(cfg.dataset_dir, cfg.labels_csv)
    _, val_loader, _, val_idx = make_loaders(ds, cfg)

    y_true, y_prob, y_pred = collect_predictions(model, val_loader, DEVICE)

    val_rows = ds.df.iloc[val_idx].reset_index(drop=True).copy()
    val_rows["y_true"]  = y_true
    val_rows["y_prob"]  = y_prob
    val_rows["y_pred"]  = y_pred
    val_rows["sep_deg"] = np.where(
        val_rows["num_targets"] == 2,
        (val_rows["target_1_angle_deg"] - val_rows["target_0_angle_deg"]).abs(),
        np.nan,
    )

    # ---- Sanity gate — these MUST match the trainer's final_report ----
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)
    print(f"total val:  Acc={acc:.4f}  Precision={p:.4f}  Recall={r:.4f}  F1={f1:.4f}")
    expected = (0.95, 0.968, 0.929, 0.948)
    if (abs(acc - expected[0]) > 0.005 or abs(p - expected[1]) > 0.005
            or abs(r - expected[2]) > 0.005 or abs(f1 - expected[3]) > 0.005):
        print("  !! WARNING: metrics differ from expected; val Subset has drifted")

    csv_cols = ["sample_id", "num_targets",
                "target_0_angle_deg", "target_0_sir_db",
                "target_1_angle_deg", "target_1_sir_db",
                "sep_deg", "snr_db", "hard_case",
                "y_true", "y_prob", "y_pred"]
    csv_path = EVAL_DIR / "val_results.csv"
    val_rows[csv_cols].to_csv(csv_path, index=False)
    print(f"  wrote {csv_path}")
    return val_rows


# =============================================================================
# §2 — PR curve + ROC + threshold tuning (Recall is the costly metric)
# =============================================================================

def section_2_pr_roc(val_rows: pd.DataFrame) -> dict:
    print("\n=== §2 — Precision-Recall + ROC + threshold tuning ===================")
    y_true = val_rows["y_true"].to_numpy()
    y_prob = val_rows["y_prob"].to_numpy()

    p_curve, r_curve, t_pr = precision_recall_curve(y_true, y_prob)
    fpr, tpr, _t_roc       = roc_curve(y_true, y_prob)
    auc_roc                = auc(fpr, tpr)

    # Highest recall subject to precision >= 0.90.  precision_recall_curve
    # returns (P, R) of length N+1 with the last point being (R=0, P=1, no
    # threshold) — drop it before searching.
    p_body, r_body = p_curve[:-1], r_curve[:-1]
    valid_mask = p_body >= 0.90
    if valid_mask.any():
        valid_idxs = np.where(valid_mask)[0]
        best_local = int(np.argmax(r_body[valid_mask]))
        idx_rec    = valid_idxs[best_local]
        t_recall   = float(t_pr[idx_rec])
        p_at_t     = float(p_body[idx_rec])
        r_at_t     = float(r_body[idx_rec])
    else:
        t_recall = 0.5; p_at_t = float("nan"); r_at_t = float("nan")

    # Highest F1
    f1_curve = 2 * p_body * r_body / np.maximum(p_body + r_body, 1e-12)
    idx_f1   = int(np.argmax(f1_curve))
    t_f1     = float(t_pr[idx_f1])
    f1_max   = float(f1_curve[idx_f1])
    p_at_f1  = float(p_body[idx_f1])
    r_at_f1  = float(r_body[idx_f1])

    # Default 0.5 operating point — for reference
    pred_05 = (y_prob >= 0.5).astype(int)
    p_05, r_05, _, _ = precision_recall_fscore_support(
        y_true, pred_05, average="binary", zero_division=0)

    print(f"  default t=0.500           :  P={p_05:.3f}  R={r_05:.3f}")
    print(f"  max-recall @ P>=0.90      :  t={t_recall:.3f}  P={p_at_t:.3f}  R={r_at_t:.3f}")
    print(f"  max-F1                     :  t={t_f1:.3f}     P={p_at_f1:.3f}  R={r_at_f1:.3f}  F1={f1_max:.3f}")
    print(f"  ROC AUC                    :  {auc_roc:.4f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")

    # PR
    ax1.plot(r_curve, p_curve, color="navy", linewidth=2)
    ax1.scatter(r_05, p_05, s=70, color="gray", edgecolor="black", zorder=5,
                label=f"t=0.5  (default)\nP={p_05:.2f}  R={r_05:.2f}")
    ax1.scatter(r_at_t, p_at_t, s=80, color="red", edgecolor="black", zorder=6,
                label=f"max-Recall | P≥0.90\nt={t_recall:.2f}  P={p_at_t:.2f}  R={r_at_t:.2f}")
    ax1.scatter(r_at_f1, p_at_f1, s=80, color="orange", edgecolor="black", zorder=6,
                label=f"max-F1\nt={t_f1:.2f}  F1={f1_max:.2f}")
    ax1.set_xlabel("Recall"); ax1.set_ylabel("Precision")
    ax1.set_title("Precision-Recall curve  —  v3 validation set")
    ax1.set_xlim(0, 1.02); ax1.set_ylim(0, 1.05)
    ax1.grid(alpha=0.3); ax1.legend(loc="lower left", fontsize=9)

    # ROC
    ax2.plot(fpr, tpr, color="navy", linewidth=2,
             label=f"ROC  (AUC = {auc_roc:.4f})")
    ax2.plot([0, 1], [0, 1], "k--", alpha=0.4, label="chance")
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate (Recall)")
    ax2.set_title(f"ROC curve")
    ax2.set_xlim(0, 1.02); ax2.set_ylim(0, 1.02)
    ax2.grid(alpha=0.3); ax2.legend(loc="lower right")

    out = EVAL_DIR / "pr_roc.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")
    return {"t_recall": t_recall, "t_f1": t_f1, "auc_roc": auc_roc}


# =============================================================================
# §3 — T1 recall by SIR bin (the headline satisfaction figure)
# =============================================================================

def section_3_t1_recall(val_rows: pd.DataFrame) -> dict:
    print("\n=== §3 — T1 recall by SIR bin =========================================")
    pos = val_rows[val_rows.y_true == 1].copy()
    bins = [15, 19, 23, 27, 31, 35]
    pos["sir_bin"] = pd.cut(pos["target_1_sir_db"], bins=bins,
                            include_lowest=True)

    summary = pos.groupby("sir_bin", observed=True).apply(
        lambda g: pd.Series({
            "n": int(len(g)),
            "n_correct": int(g["y_pred"].sum()),
            "recall": float(g["y_pred"].mean()) if len(g) else float("nan"),
        }), include_groups=False,
    )
    print(summary.to_string())

    t1_pos    = pos[pos["target_1_sir_db"] >= 23.0]
    t1_recall = float(t1_pos["y_pred"].mean()) if len(t1_pos) else float("nan")
    print(f"\nT1 recall (SIR >= 23 dB, n={len(t1_pos)})  =  {t1_recall:.4f}")

    labels = [f"{b}–{e}" for b, e in zip(bins[:-1], bins[1:])]
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    bars = ax.bar(labels, summary["recall"],
                  color="steelblue", edgecolor="black", linewidth=0.8)
    for bar, n, c in zip(bars, summary["n"], summary["n_correct"]):
        h = bar.get_height() if not np.isnan(bar.get_height()) else 0.0
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02,
                f"{int(c)}/{int(n)}", ha="center", va="bottom", fontsize=10)
    ax.axvline(1.5, color="red", linestyle="--", linewidth=1.5, alpha=0.7,
               label="T1 threshold  (SIR = 23 dB,  sidelobe +10 dB above quiet)")
    ax.axhline(t1_recall, color="darkgreen", linestyle=":",
               linewidth=1.5, alpha=0.8,
               label=f"T1 recall  =  {t1_recall:.3f}")
    ax.set_xlabel("SIR bin  (dB, quiet target below loud)")
    ax.set_ylabel("Recall  (detection rate of quiet vessel)")
    ax.set_ylim(0, 1.12)
    ax.set_title("Recall vs SIR  —  Detection of the buried quiet vessel")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="lower left", fontsize=10)

    out = EVAL_DIR / "t1_recall_by_sir.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")
    return {"t1_recall": t1_recall, "summary": summary}


# =============================================================================
# §4 — Per-difficulty heatmap (SIR × SNR)
# =============================================================================

def section_4_heatmap(val_rows: pd.DataFrame) -> None:
    print("\n=== §4 — Recall heatmap (SIR × SNR) ===================================")
    pos = val_rows[val_rows.y_true == 1].copy()
    sir_bins = [15, 19, 23, 27, 31, 35]
    snr_bins = [-5, 0, 5, 10, 15]
    pos["sir_bin"] = pd.cut(pos["target_1_sir_db"], bins=sir_bins,
                            include_lowest=True)
    pos["snr_bin"] = pd.cut(pos["snr_db"], bins=snr_bins,
                            include_lowest=True)

    tab = pos.groupby(["snr_bin", "sir_bin"], observed=False).agg(
        n         = ("y_pred", "count"),
        n_correct = ("y_pred", "sum"),
    )
    tab["recall"] = np.where(tab["n"] > 0, tab["n_correct"] / tab["n"], np.nan)
    recall_grid = tab["recall"].unstack(level="sir_bin")
    annot_grid  = tab.apply(
        lambda row: (f"{int(row['n_correct'])}/{int(row['n'])}"
                     if row["n"] > 0 else "—"),
        axis=1,
    ).unstack(level="sir_bin")
    # Show ascending SIR left→right (already from pd.cut), low SNR at BOTTOM
    recall_grid = recall_grid.iloc[::-1]
    annot_grid  = annot_grid.iloc[::-1]

    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    sns.heatmap(recall_grid, annot=annot_grid, fmt="s",
                cmap="RdYlGn", vmin=0.0, vmax=1.0,
                linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Recall"},
                ax=ax, annot_kws={"fontsize": 11})
    ax.set_xlabel("SIR bin  (dB)")
    ax.set_ylabel("SNR bin  (dB, element-level)")
    ax.set_title("Recall by  (SIR, SNR)  —  v3 positives")

    out = EVAL_DIR / "accuracy_heatmap.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")


# =============================================================================
# §5 — Misses & false-alarms gallery (stdout)
# =============================================================================

def section_5_failures(val_rows: pd.DataFrame) -> None:
    print("\n=== §5 — Misses & false-alarms ========================================")
    misses = (val_rows[(val_rows.y_true == 1) & (val_rows.y_pred == 0)]
              .sort_values("y_prob"))
    fps    = (val_rows[(val_rows.y_true == 0) & (val_rows.y_pred == 1)]
              .sort_values("y_prob", ascending=False))

    cols = ["sample_id", "target_0_sir_db", "target_1_sir_db", "snr_db",
            "sep_deg", "hard_case", "y_prob"]

    def show(name, df):
        print(f"\n  {name} ({len(df)}):")
        if not len(df):
            print("    (none)")
            return
        with pd.option_context("display.float_format", "{:7.3f}".format,
                               "display.width", 220,
                               "display.max_colwidth", 40):
            print(df[cols].to_string(index=False))
        # QA PNGs only exist for samples 0..49
        qa = df[df.sample_id < 50]
        if len(qa):
            print(f"    QA plots available ({len(qa)}):")
            for sid in qa.sample_id:
                p = V3_DATASET / "plots" / f"sample_{int(sid):06d}.png"
                if p.exists():
                    print(f"      {p}")

    show("MISSED quiet vessels  (false negatives)", misses)
    show("FALSE alarms          (false positives)", fps)


# =============================================================================
# §6 — Cross-dataset robustness
# =============================================================================

def section_6_cross_dataset(model: DualBranchNet) -> dict:
    print("\n=== §6 — Cross-dataset robustness =====================================")
    results = {}
    for tag, dpath in [("v1 (easy)",    V1_DATASET),
                       ("v2 (medium)",  V2_DATASET),
                       ("v3 (trained)", V3_DATASET)]:
        ds = SonarDualDataset(dpath, "labels.csv")
        loader = DataLoader(ds, batch_size=32, shuffle=False)
        y_true, y_prob, y_pred = collect_predictions(model, loader, DEVICE)
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0)
        results[tag] = {"n": len(ds), "acc": acc, "p": p, "r": r, "f1": f1}
        print(f"  {tag:14s}: n={len(ds)}  "
              f"Acc={acc:.3f}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}")

    tags = list(results.keys())
    accs   = [results[t]["acc"] for t in tags]
    precs  = [results[t]["p"]   for t in tags]
    recs   = [results[t]["r"]   for t in tags]
    f1s    = [results[t]["f1"]  for t in tags]

    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    x = np.arange(len(tags))
    w = 0.20
    ax.bar(x - 1.5*w, accs,  w, label="Accuracy",  color="#3a78c2",
           edgecolor="black", linewidth=0.6)
    ax.bar(x - 0.5*w, precs, w, label="Precision", color="#5fa05f",
           edgecolor="black", linewidth=0.6)
    ax.bar(x + 0.5*w, recs,  w, label="Recall",    color="#d6a93b",
           edgecolor="black", linewidth=0.6)
    ax.bar(x + 1.5*w, f1s,   w, label="F1",        color="#b94c75",
           edgecolor="black", linewidth=0.6)
    # Value labels above bars
    for offset, vals in zip([-1.5*w, -0.5*w, 0.5*w, 1.5*w],
                            [accs, precs, recs, f1s]):
        for xi, v in zip(x, vals):
            ax.text(xi + offset, v + 0.012, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(tags)
    ax.set_ylim(0, 1.10)
    ax.set_title("Cross-dataset robustness  —  dualnet_v3 applied to all three difficulties")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(loc="lower right", fontsize=10)

    out = EVAL_DIR / "cross_dataset.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  wrote {out}")
    return results


# =============================================================================
# main
# =============================================================================

if __name__ == "__main__":
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device   : {DEVICE}")
    print(f"eval out : {EVAL_DIR}")

    model    = load_v3_model()
    val_rows = section_1_trace(model)
    section_2_pr_roc(val_rows)
    section_3_t1_recall(val_rows)
    section_4_heatmap(val_rows)
    section_5_failures(val_rows)
    section_6_cross_dataset(model)

    print(f"\nALL DONE  —  outputs in {EVAL_DIR}")
