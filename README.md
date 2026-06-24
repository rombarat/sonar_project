# Detecting a Quiet Vessel Hidden in Sonar Sidelobes

**Final project — Department of Electrical and Computer Engineering**

A synthetic sonar dataset and a dual-branch convolutional neural network for detecting a quiet vessel that is acoustically masked by the sidelobe energy of a nearby louder vessel, after Delay-and-Sum (DAS) beamforming on a 100-element Uniform Linear Array (ULA).

---

## The problem

When two vessels are close in angle (within a few degrees), DAS beamforming suppresses neither — the louder vessel's sidelobes can exceed the quiet one's main-lobe power at the focus point. Classical signal-counting algorithms (MUSIC, MDL, AIC) assume white noise and struggle badly with coloured, signal-like interference. We asked: can a neural network learn to distinguish "one source" from "two sources" directly from the beamformed output, even when the second source is buried in sidelobes?

The precise condition we set ourselves (T1) is: **SIR ≥ 23 dB, meaning the loud vessel's sidelobe is more than 10 dB above the quiet vessel**.

## Repository layout

```
sonar_simulator.py       — ULA simulation, DAS beamforming, Welch PSD, dataset generation
train_sonar_model.py     — DualBranchNet architecture, training loop, dataset class
evaluate_v3.py           — Full evaluation: PR/ROC curves, T1 recall, heatmap, cross-dataset

runs/
  dualnet_v3/
    best_model.pth       — Trained weights (epoch 5, val Acc 95.0%)
    history.png          — Training / validation loss and accuracy curves
    confusion_matrix.png — Confusion matrix on the 200-sample validation set
    eval/
      pr_roc.png         — Precision-Recall and ROC curves with operating points
      t1_recall_by_sir.png — Recall broken down by SIR bin (T1 target regime)
      accuracy_heatmap.png — Accuracy per SIR × SNR cell (shows where it fails)
      cross_dataset.png  — Generalisation test: v1 (easy) and v2 (mid) datasets
      block_diagram.png  — System architecture overview
      val_results.csv    — Per-sample predictions for the validation set

docs/
  Final Report.docx      — Full academic report following the department template
  Poster.pdf             — Conference-style poster summarising results
```

## How to run

### 1. Generate a dataset

```bash
python sonar_simulator.py --n_samples 1000 --out_dir synth_dataset_1k_v3 \
    --snr_min -5 --snr_max 15 --sir_min 15 --sir_max 35 --hard_case_frac 0.8
```

This writes `labels.csv` and `psd/<id>.npz` (1D Welch PSD + 2D angle×freq matrix) for each scene.

### 2. Train

```bash
python train_sonar_model.py --dataset synth_dataset_1k_v3 --epochs 30 \
    --run_name dualnet_v3
```

Checkpoints land in `runs/dualnet_v3/`. Training is CPU-only; 30 epochs on 800 scenes takes about 20 minutes.

### 3. Evaluate

```bash
python evaluate_v3.py
```

Produces all figures in `runs/dualnet_v3/eval/` and prints the headline metrics.

## Results (DualBranchNet v3)

| Metric | Value |
|---|---|
| Accuracy | 95.0% |
| Precision | 96.8% |
| Recall | 92.9% |
| F1 | 94.8% |
| ROC AUC | 0.988 |
| T1 recall (SIR ≥ 23 dB) | 88.5% |

At threshold 0.20 (recall-maximising, precision ≥ 90%): recall rises to 98%.

Cross-dataset generalisation: v1 (easy, SNR +5–20 dB) → 87.1% Acc; v2 (mid-difficulty) → 96.9% Acc.

## Extension — realistic ocean ambient noise (white → colored)

The base model trains and tests with **White Gaussian Noise**, which is not what a real
hydrophone array hears. We added physically-grounded **ocean ambient noise** after the
**Wenz curves (1962)** and **Knudsen spectra (1948)** — `ocean_deep` (wind-driven
−17 dB/decade slope + distant-shipping hump) and `ocean_shallow` (gentler −12 dB/decade,
elevated coastal spectrum) — plus **physics hardening** (per-element gain/phase
miscalibration, array position jitter, and multipath) so the scenes aren't trivially
predictable, and re-ran the whole pipeline.

| Noise type | White-noise model (zero-shot) | Model retrained on it | T1 recall (SIR≥23) |
|---|---|---|---|
| White (control) | 95.0% Acc | 98.0% Acc | 0.969 |
| `ocean_deep` | **52.0% Acc** (AUC still 0.974) | **96.0% Acc** | **0.897** |
| `ocean_shallow` | **52.0% Acc** (AUC still 0.990) | **94.0% Acc** | **0.897** |

**Finding:** a white-noise-trained model **collapses to chance** on ocean noise at its
default threshold (it false-alarms constantly), but its **ranking ability survives
(AUC ≈ 0.97–0.99)** — the failure is *calibration/normalization*, not capacity. **Retraining
on the colored noise recovers performance to 94–96%**, and the model then **degrades
gracefully in the hardest regime** (T1 recall ≈ 0.90, matching the original real-data 0.885),
confirming it genuinely solves the sidelobe-masking problem rather than a shortcut.

Full methodology, figures, and reproduction steps: **[`EXPERIMENT_COLORED_NOISE.md`](EXPERIMENT_COLORED_NOISE.md)**.
New/changed files: `sonar_simulator.py` (ocean noise types + physics hardening),
`make_sources.py`, `gen_dataset.py`, `train_on.py`, `compare_results.py`, `breakdown.py`,
and figures in `experiment_colored/`.

## Extension — vessel counting (1 / 2 / 3) at a suspected bearing ≤ 5°

A **separate** extension that changes the *task*: instead of binary presence detection, the
model **counts vessels (1 / 2 / 3)**, with the suspected/quiet vessel placed anywhere within
**5°** of the loud one. Because a sidelobe of the loud vessel can fall far from its main lobe
and land on a quiet bearing, the question becomes *"is there really a vessel at this 5°
bearing, or just a sidelobe of the big one?"*

| Dataset | Exact-count accuracy (1/2/3) | 1-vs-≥2 accuracy |
|---|---|---|
| `ocean_deep` | 0.62 | **0.93** |
| `white_ctrl` | 0.65 | **0.94** |

**Finding:** presence detection is reliable even at 5° (**93–94%** for "real vessel vs.
sidelobe"), but *exact* enumeration of 2 vs 3 buried contacts is genuinely hard (~50%) — all
error is off-by-one (2↔3), never wild, which is the honest expected behaviour.

Full methodology, confusion matrices, and reproduction: **[`EXPERIMENT_VESSEL_COUNTING.md`](EXPERIMENT_VESSEL_COUNTING.md)**.
New files (the binary pipeline is untouched): `gen_count.py`, `train_count.py`,
`resume_gen.py`, `count_report.py`, and figures in `experiment_counting/`.

## Dependencies

```
python >= 3.10
numpy, scipy, pandas, matplotlib, seaborn
torch >= 2.0
scikit-learn
```

No GPU required.
