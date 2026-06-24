# Sonar Project — Complete Explanation Guide

> **Purpose of this file.** This is a single, self-contained briefing on the entire
> `sonar_project` repository. It is written so that another AI agent (or a person) can
> read it once and then explain *any* part of the project — the physics, the code, the
> data, the model, the results — back to you, without needing to re-read the source.
> Everything important is restated here in plain language *and* tied to the exact files
> and line ranges where it lives.
>
> Repo: https://github.com/rombarat/sonar_project

---

## 0. The one-paragraph summary

This is an academic final project (Electrical & Computer Engineering). The goal is to
detect a **quiet boat that is acoustically "hidden"** next to a much **louder boat**,
using a microphone-like array of underwater sensors (a sonar array). When the two boats
are very close together in angle, the standard processing technique (**Delay-and-Sum
beamforming**) cannot cleanly separate them — the loud boat's "sidelobe" energy spills
over and buries the quiet boat. The project (1) builds a **physics simulator** that
generates realistic fake sonar scenes with known answers, (2) trains a **dual-branch
neural network** to answer one yes/no question — *"is there a second (quiet) boat
present, or just one?"* — and (3) **evaluates** how well it works, especially in the
hardest physical conditions. Final result: **95% accuracy, 0.988 ROC-AUC.**

---

## 1. The real-world problem (the "why")

### 1.1 The physical setup
- A **Uniform Linear Array (ULA)** = a straight line of evenly-spaced acoustic sensors
  (hydrophones). The final dataset uses **100 elements** spaced half a wavelength apart.
- Such an array can "listen in a direction" by combining its sensors with the right time
  delays. This is **beamforming**. The simplest version is **Delay-and-Sum (DAS)**: delay
  each sensor so a wave coming from the chosen angle adds up in phase, then sum.
- **Angular resolution** of this 100-element array ≈ **1.1°** at broadside (straight
  ahead). Two ships 800 m apart at 5 km range are *less than 1° apart* — inside a single
  beam. So they cannot be resolved by pointing the beam alone.

### 1.2 Why this is hard — sidelobes
- A beam is not a clean pencil. It has a **main lobe** (where you're pointing) plus
  **sidelobes** — smaller bumps of sensitivity at other angles. For a uniform DAS array
  the **first sidelobe is at −13 dB** relative to the main lobe.
- Now suppose the loud boat is **30 dB louder** than the quiet boat. Its sidelobe leaking
  into the quiet boat's direction is at `−13 + 30 = +17 dB` — i.e. **17 dB *stronger*
  than the quiet boat you are trying to hear**. The thing masking your target is louder
  than the target.

### 1.3 Why classical methods fail here
- Classical "how many sources are there?" algorithms — **MUSIC, AIC, MDL** — assume the
  background interference is **white noise** (flat, structureless). But here the
  interference is the loud boat's sidelobe: **coloured, signal-like, and structured**.
  These algorithms miscount in this regime.
- **The project's question:** Can a neural network, trained on the actual statistical
  structure of these scenes, learn to tell "one boat" from "two boats" *directly from the
  beamformed output*, even when the second boat is buried in sidelobes?

### 1.4 The precise target condition — "T1"
The project sets itself a concrete success criterion called **T1**:

> **T1: SIR ≥ 23 dB**, meaning the loud boat's *sidelobe* is **more than 10 dB above** the
> quiet boat. (Because sidelobe ≈ −13 dB, an SIR of ~23 dB puts the sidelobe roughly
> +10 dB above the quiet target.)

**T1 is the hardest masking regime the project commits to handling.** A "T2" (intensity
difference only 3–5 dB) was identified as future work, not done.

### 1.5 Key vocabulary (used everywhere below)
| Term | Meaning |
|---|---|
| **AoA / bearing** | Angle of Arrival — the direction a source is in, in degrees. |
| **SNR** | Signal-to-Noise Ratio — target strength vs. ambient noise (at the sensor). |
| **SIR** | Signal-to-Interference Ratio — **loud boat vs. quiet boat**. Higher SIR = quiet boat is *more* buried = *harder*. |
| **DAS** | Delay-and-Sum beamforming — the basic "listen in a direction" operation. |
| **PSD** | Power Spectral Density — how signal power is distributed across frequency. |
| **Welch PSD** | A standard, smoothed way to estimate the PSD by averaging over overlapping windows. |
| **Positive / Negative** | Positive = 2 boats (quiet one present). Negative = 1 boat only. |

---

## 2. Repository map

```
sonar_project/
├── README.md              ← short usage + headline results (start here for "how to run")
├── APPROACH.md            ← the narrative: ideas, dead-ends, why each decision was made
├── PROJECT_EXPLANATION.md ← THIS FILE (the full briefing)
├── .gitignore             ← excludes the big datasets and old runs from git
│
├── sonar_simulator.py     ← (871 lines) physics simulator + dataset generator
├── train_sonar_model.py   ← (545 lines) the neural network + training loop
├── evaluate_v3.py         ← (416 lines) full evaluation, produces all the figures
│
├── runs/
│   └── dualnet_v3/                  ← the FINAL trained model and its outputs
│       ├── best_model.pth           ← trained weights (epoch 5, val acc 95.0%)
│       ├── history.png              ← loss/accuracy curves over training
│       ├── confusion_matrix.png     ← confusion matrix on the 200-sample val set
│       └── eval/
│           ├── pr_roc.png           ← Precision-Recall + ROC curves
│           ├── t1_recall_by_sir.png ← recall broken down by SIR (the T1 figure)
│           ├── accuracy_heatmap.png ← recall per (SIR × SNR) cell — shows where it fails
│           ├── cross_dataset.png    ← generalisation to v1/v2 datasets
│           ├── block_diagram.png    ← system architecture diagram
│           └── val_results.csv      ← per-sample predictions for the val set
│
└── docs/
    ├── Final Report.docx            ← full academic report (department template)
    └── Poster.pdf                   ← conference-style summary poster
```

**Important:** The actual datasets (`synth_dataset_1k`, `synth_dataset_1k_hard`,
`synth_dataset_1k_v3`) are **NOT in the repo** — they are gitignored because each is
~400 MB of `.npz` files. You must **regenerate them with the simulator** to retrain or
re-evaluate. Only the trained final model (`best_model.pth`) and the result figures are
committed.

**There are three datasets referenced (v1/v2/v3) — see §6 for what each is.**

---

## 3. The dataflow at a glance

```
                         sonar_simulator.py
   .wav source clips ──►  ┌─────────────────────────────────────────┐
   (real recordings)      │ 1. Sample a scene (1 or 2 boats, random  │
                          │    angles, random SIR & SNR)             │
                          │ 2. Simulate the wave hitting all 100     │
                          │    sensors (far-field plane wave)        │
                          │ 3. Add ambient noise                     │
                          │ 4. DAS-beamform + Welch-PSD it two ways: │
                          │      psd_1d  (1D: focus angle only)      │
                          │      psd_2d  (2D: angle × frequency map)  │
                          └─────────────────────────────────────────┘
                                          │
                       writes per sample: │ .npz (psd_1d, psd_2d, axes)
                                          │ .wav (raw central sensor, ref only)
                                          │ .png (QA picture)  + labels.csv row
                                          ▼
                         train_sonar_model.py
                          ┌─────────────────────────────────────────┐
   labels.csv + .npz ───► │ SonarDualDataset: load, normalise        │
                          │ DualBranchNet:                           │
                          │   Branch1D(psd_1d) ─┐                     │
                          │   Branch2D(psd_2d) ─┴► concat ► MLP ► 1   │
                          │                              logit (0/1)  │
                          │ fit(): AdamW, BCE loss, save best ckpt    │
                          └─────────────────────────────────────────┘
                                          │ best_model.pth
                                          ▼
                         evaluate_v3.py
                          ┌─────────────────────────────────────────┐
                          │ Reload ckpt, rebuild the SAME val split, │
                          │ produce PR/ROC, T1-recall, heatmap,      │
                          │ cross-dataset robustness, failure list   │
                          └─────────────────────────────────────────┘
```

---

## 4. `sonar_simulator.py` — the physics engine & dataset generator

**Role:** Manufacture labelled training scenes. Because we control the simulation, we
*know* the true answer (1 boat or 2) for every sample — that's the supervision signal.

### 4.1 How a scene is built (the physics)
Everything is **far-field, plane-wave, narrowband**: each source is a point far away, so
its wavefront arrives as a flat plane tilted at the source's angle.

The core equation (docstring, `sonar_simulator.py:201`) for the signal at sensor *n*:
```
X_n(f) = A · S(f) · exp(−j·2π·f·x_n·sin(θ) / c)
```
- `A` = amplitude (sets how loud this source is → controls SIR),
- `S(f)` = the source's own sound spectrum (taken from a real `.wav` clip),
- `x_n` = position of sensor *n* along the array,
- `θ` = source angle, `c` = speed of sound (1500 m/s in water),
- the `exp(...)` term = the **per-sensor phase delay** that encodes direction.

### 4.2 Configuration is fully centralised (dataclasses)
All "knobs" live in dataclasses near the top so nothing is hard-coded deep in the logic:
- `ArrayParams` (`:62`) — number of elements, spacing, sound speed, design frequency.
- `NoiseParams` (`:70`) — noise colour and SNR range.
- `WelchParams` (`:80`) — PSD estimator window/segment settings.
- `SimConfig` (`:87`) — the master config tying it all together (target counts, SIR
  range, "hard case" probability, angle ranges, the angle-sweep grid, etc.).

> ⚠️ **The dataclass *defaults* are NOT what built the real dataset.** E.g. the default
> `num_elements = 16` and `sir_range_db = (0, 10)`. The **actual final dataset** was made
> by the `__main__` block at the bottom (`:782`–`:836`) which overrides these to
> **`num_elements = 100`, `sir_range_db = (15, 35)`, `snr_range_db = (−5, 15)`**, etc.
> When explaining "what settings made the data," **always read the `__main__` block**,
> not the dataclass defaults.

### 4.3 Scene sampling — how 1-vs-2 boats and difficulty are chosen
`_sample_scene()` (`:475`):
1. Randomly pick **1 or 2 targets**.
2. Place the **loud target** at a random bearing. By definition its SIR = 0 dB (it's the
   reference).
3. If 2 targets, decide **hard case** with probability `p_hard_case` (set to **0.80** in
   the final run):
   - **Hard case** → the quiet target is forced to within **0.1°–1.5°** of the loud one
     (inside the main lobe / first sidelobe — the brutal regime).
   - **Easy case** → the quiet target is **20°–60°** away (trivially separable).
   - A **1-target scene is always "easy"** (nothing to mask).
4. Draw the quiet target's **SIR** from the configured range (15–35 dB).
5. Choose the **steering angle** (where the 1D "focus" beam will point): toward the
   quiet target, plus a small realistic **pointing error** (`steering_error_deg = 0.5°`).
   For 1-target scenes it steers at a random "ghost" angle near the loud target (so the
   network can't cheat by noticing "the beam is pointed at nothing").
6. Draw the **SNR** for ambient noise.

### 4.4 Building the sensor data and the two model inputs
`generate_one()` (`:544`):
1. Superpose all sources at the array (`propagate_source`, `:336`) — amplitude
   `A = 10^(−SIR/20)` so loud = 1.0, quiet < 1.0.
2. Add ambient noise (`make_noise`, `:357`) scaled to hit the target SNR.
3. Produce **two complementary representations** (this is the heart of the design):
   - **`psd_1d` — "1D Focus":** DAS-beamform at the (jittered) quiet-target angle, then a
     Welch PSD → a **180-bin frequency curve**. *"If a source is right here, what does its
     spectrum look like?"* A buried second source leaves a spectral fingerprint here that
     differs from pure noise.
   - **`psd_2d` — "2D Global Context":** run the Welch PSD at **every angle** from −90°
     to +90° in 1° steps → a **181 angle × 180 frequency image**. This is a spatial energy
     map. The loud boat's sidelobe pattern shows up as a structured ridge; a quiet second
     boat adds a faint extra peak at a slightly different angle.

   **Why both?** The 1D view has fine frequency detail but no spatial context. The 2D view
   has spatial context but noisier per-angle spectra. The network fuses both. (`APPROACH.md`
   §"Why two input representations?".)

### 4.5 A real performance optimisation worth knowing
`welch_beam_sweep()` (`:391`) computes the 2D map. Doing it naively = running Welch 181
separate times = very slow. Instead it computes the **per-channel STFT once** and reuses
it for every steering angle (steering becomes a cheap phase multiply in the frequency
domain). Result: **~10× faster, numerically identical** to the naive loop. This is a
genuine engineering contribution, mentioned in both the code and `APPROACH.md`.

### 4.6 Extensibility: pluggable noise
There's a small **noise registry** (`:135`–`:190`): `@register_noise("name")` lets you add
new noise colours (white `WGN`, `pink`, `brown`) without touching the simulator core. The
final dataset uses **white Gaussian noise (`WGN`)**.

### 4.7 What gets written per sample (`run_batch`, `:668`)
- `psd/sample_XXXXXX.npz` — `psd_1d`, `psd_2d`, and the frequency/angle axes. **This is
  what the model trains on.**
- `wav/sample_XXXXXX.wav` — the raw central sensor signal (reference/inspection only;
  **not** beamformed, **not** used in training).
- `plots/sample_XXXXXX.png` — a QA figure (only the first N samples, to save time).
- a row in `labels.csv` — the ground truth (num_targets, angles, SIRs, SNR, hard_case…).
- `config.json` — a full snapshot of the config used (for reproducibility).

---

## 5. `train_sonar_model.py` — the neural network and training

### 5.1 The task as the model sees it
Pure **binary classification**: output `1` if 2 boats (quiet one present), `0` if 1 boat.
The model never sees raw audio — only the two PSD representations. It is *forced* to work
with the same blurred, sidelobe-contaminated data a real sonar operator would have.

### 5.2 The critical normalisation decision (don't skip this)
`log_minmax_fixed()` (`:130`) + the long comment at `:100`–`:127`.

- The PSDs are raw linear power. The **first attempt used per-sample Z-score**
  normalisation (subtract each sample's own mean, divide by its own std).
- **This silently destroyed the signal.** Z-scoring rescales every sample to unit
  variance, so a scene with a loud sidelobe and a scene with no interference can look
  *identical* if their spectral *shapes* match. The **absolute amplitude difference** —
  which is exactly what distinguishes "buried second boat" from "noise" — was being zeroed
  out before the network ever saw it.
- **The fix:** a **global, fixed-range dB → [0,1] map**, identical for every sample:
  `dB = 10·log10(power)`, then linearly map `[−100 dB, −10 dB] → [0, 1]`, then clip. These
  bounds were chosen by surveying the real data distribution and are **held fixed across
  all samples and all evaluations.** This preserves true absolute brightness.
- **This is one of the most important lessons in the whole project** — it's the difference
  between the model learning the real physics vs. learning nothing useful. (`APPROACH.md`
  §"Dataset v1 and v2: what went wrong".)

### 5.3 The dataset wrapper
`SonarDualDataset` (`:143`) reads `labels.csv`, and for each index loads the matching
`.npz`, applies the fixed normalisation, and returns:
- `psd_1d` as a `(1, F)` tensor (1-channel "signal"),
- `psd_2d` as a `(1, A, F)` tensor (1-channel "image"),
- `label` as a scalar `0.0`/`1.0`.

### 5.4 The architecture — `DualBranchNet` (~1.55 M parameters)
Two parallel branches, then fusion:

**Branch 1D** (`Branch1D`, `:211`) — processes `psd_1d`:
- 3 conv layers: **32 → 64 → 128** channels, kernel sizes **7 → 5 → 3**, each with
  BatchNorm + ReLU + MaxPool. Small kernels chase narrow tonal spikes.
- Ends with `AdaptiveAvgPool1d(8)` → flattened to a **1024-dim** feature vector.

**Branch 2D** (`Branch2D`, `:236`) — processes `psd_2d` as a 1-channel image:
- **VGG-style:** 4 conv blocks **32 → 64 → 128 → 256** channels (3×3 kernels, two convs
  each), BatchNorm + ReLU, 2×2 MaxPool after each block.
- Global Average Pooling → a **256-dim** feature vector. Learns spatial-spectral structure
  (sidelobe pattern, the faint second ridge).

**Fusion head** (`DualBranchNet`, `:267`):
- Concatenate the two feature vectors → **1280 dims**.
- MLP: `1280 → 256 → 64 → 1`, with ReLU and **0.3 dropout** between layers.
- Outputs a single **raw logit** (paired with `BCEWithLogitsLoss` for numerical stability;
  `sigmoid` is applied only at inference/metric time).

> **Why BatchNorm everywhere in the 2D branch?** It wasn't in the first design. They
> observed the 2D branch's gradients were ~10× larger than the 1D branch's, so the 1D
> branch contributed almost nothing early in training. Adding BatchNorm made both branches
> converge at comparable rates. (`APPROACH.md` §"The network architecture".)

> 📝 **Doc-vs-code nuance to mention if asked:** `APPROACH.md` describes the 1D branch as
> "GAP to 128-d, then a linear projection to 1024." The actual code reaches 1024 via
> `AdaptiveAvgPool1d(8)` (128 channels × 8 = 1024), with **no separate linear projection**.
> Same output size, slightly different wording. Minor — flag it only if precision matters.

### 5.5 Training procedure (`fit`, `:356`)
- Optimiser **AdamW**, learning rate **1e-3**, weight decay **1e-4**.
- Loss **BCEWithLogitsLoss**.
- **ReduceLROnPlateau** scheduler: halves the LR when validation loss stalls for 3 epochs.
- **Gradient clipping** to norm **1.0** (prevents occasional spikes).
- **Stratified 80/20 train/val split** (`make_loaders`, `:296`) so the val set has the same
  class balance and hard-case proportion as training.
- Saves the **best checkpoint** during training. (See the note below on the criterion.)
- Runs **CPU-only**; ~20 minutes for 30 epochs over 800 training samples.
- Device auto-selects CUDA → MPS → CPU (`pick_device`, `:88`).

> ⚠️ **A real inconsistency to be aware of (and you can mention honestly):** the prose
> (README + APPROACH) says the best checkpoint was chosen "by validation **accuracy**."
> The code in `fit()` actually saves the checkpoint with the **lowest validation loss**
> (`is_best = va_loss < best_val`, `:389`). In practice both pointed near epoch 5 / 95%
> val acc, so the headline number stands — but if someone asks "best by accuracy or loss?",
> the **code says loss.** This is the kind of small drift worth surfacing rather than
> papering over.

### 5.6 Reporting (`final_report`, `:433`)
Computes Accuracy, Precision, **Recall** (highlighted — a *missed quiet vessel* is the
costly failure mode), and F1, plus a confusion-matrix PNG. Default decision threshold 0.5.

---

## 6. The three datasets (v1, v2, v3) — the iteration story

This is central to understanding the project, because **the journey is part of the
contribution.** (`APPROACH.md` §§"Dataset v1 and v2" and "Dataset v3".)

| Dataset | Folder | What it is | Why it existed / what went wrong |
|---|---|---|---|
| **v1 (easy)** | `synth_dataset_1k` | SNR +5–20 dB, uniform parameters | The model mostly learned **easy, well-separated cases** and was dragged across the decision boundary by raw loudness, not geometry. Too easy. |
| **v2 (mid/"hard")** | `synth_dataset_1k_hard` | More tight-separation (≤1.5°) scenes | Better on tight angles, **but** a normalisation audit revealed the **Z-score bug** (§5.2) was erasing the absolute-amplitude signal. |
| **v3 (final)** | `synth_dataset_1k_v3` | The corrected, hardest dataset | **(a)** SNR extended down to −5 dB; SIR 15–35 dB. **(b)** 80% of positives have separation ≤1.5°. **(c)** 58% of positives in the **T1 regime** (SIR ≥ 23 dB) — so the model is genuinely *trained* on the hard condition, not just tested on it. **(d)** Fixed normalisation. |

**Key insight:** v3 generalises correctly *because* of (1) broader difficulty coverage and
(2) the corrected normalisation. v1 and v2 did not. The **final model `dualnet_v3` is
trained on v3** and then tested on v1 and v2 as out-of-distribution robustness probes.

---

## 7. `evaluate_v3.py` — the full evaluation suite

Self-contained, reads only artifacts already on disk (no retraining). It **rebuilds the
exact same validation split** the trainer used (same seed 42, same 80/20) so predictions
line up with the original training. It even has a **sanity gate** (`:116`) that warns if
the recomputed metrics drift from the expected `(0.95, 0.968, 0.929, 0.948)` — meaning the
split was reconstructed wrong.

It runs six sections, each producing a figure and/or stdout:

1. **§1 Per-sample trace** (`:87`) → `val_results.csv`: every val sample with its true
   label, predicted probability, prediction, and angular separation.
2. **§2 PR + ROC + threshold tuning** (`:136`) → `pr_roc.png`. Finds the
   **recall-maximising threshold subject to precision ≥ 0.90** (because *missing* a quiet
   vessel is the expensive error). At **threshold 0.20**, recall rises to **~98%**.
3. **§3 T1 recall by SIR bin** (`:214`) → `t1_recall_by_sir.png`: recall broken out by SIR
   band. **T1 recall (SIR ≥ 23 dB) = 88.5%.** Lower than overall recall — *correctly*,
   because T1 is the harder subset. Recall decreases monotonically as SIR rises (harder
   masking → harder detection). This is the headline "did we meet the target" figure.
4. **§4 Recall heatmap (SIR × SNR)** (`:265`) → `accuracy_heatmap.png`: shows **where** the
   model fails — concentrated in the **low-SNR, high-SIR corner** (noisy *and* heavily
   masked), exactly the physically hardest regime where *any* algorithm should struggle.
5. **§5 Failure gallery** (`:310`): lists the false negatives (missed vessels) and false
   positives (false alarms) to stdout, with pointers to QA plots.
6. **§6 Cross-dataset robustness** (`:346`) → `cross_dataset.png`: applies the v3 model to
   v1, v2, v3. **v1 → 87.1% acc** (different class balance/geometry, so lower makes sense),
   **v2 → 96.9% acc** (essentially matches v3 → not overfit to v3-specific noise).

---

## 8. The results (final model `dualnet_v3`)

From `README.md` and the evaluation outputs:

| Metric | Value | Plain meaning |
|---|---|---|
| **Accuracy** | **95.0%** | Overall fraction correct on the 200-sample val set. |
| **Precision** | **96.8%** | When it says "2 boats," it's right 96.8% of the time (few false alarms). |
| **Recall** | **92.9%** | It catches 92.9% of the real quiet vessels. |
| **F1** | **94.8%** | Balance of precision and recall. |
| **ROC AUC** | **0.988** | Near-perfect ranking of positives above negatives (1.0 = perfect). |
| **T1 recall (SIR ≥ 23 dB)** | **88.5%** | Detection rate in the hardest committed regime. |

- At **threshold 0.20** (recall-max with precision ≥ 90%): **recall → ~98%.**
- **Cross-dataset:** v1 → 87.1%, v2 → 96.9%.
- **Best checkpoint:** epoch 5, val acc 95.0% (training over-fits if pushed further;
  early-stopping via best-checkpoint selection handles this).
- **Where it fails:** almost entirely the low-SNR + high-SIR corner — the physically
  hardest scenes. The model fails *where physics says everyone should fail*, which is the
  scientifically reassuring outcome.

### Reading `val_results.csv`
Columns: `sample_id, num_targets, target_0_angle_deg, target_0_sir_db,
target_1_angle_deg, target_1_sir_db, sep_deg, snr_db, hard_case, y_true, y_prob, y_pred`.
- `target_0` is always the **loud** boat (SIR = 0). `target_1` is the **quiet** boat.
- `sep_deg` = angular separation (only defined for 2-boat scenes).
- `y_prob` = model's probability of "2 boats"; `y_pred` = 1 if `y_prob ≥ 0.5`.
- Example row: `sample 820`, 2 boats only **0.81° apart**, SIR 16.7 dB, SNR −3.1 dB
  (hard) → `y_prob = 0.999` ✅ correctly detected despite being a tight, noisy scene.

---

## 9. How to run it (from README)

Dependencies: `python ≥ 3.10`, `numpy, scipy, pandas, matplotlib, seaborn, torch ≥ 2.0,
scikit-learn` (plus `tqdm` for the simulator). **No GPU required.**

```bash
# 1. Generate a dataset (writes labels.csv + psd/<id>.npz per scene)
python sonar_simulator.py --n_samples 1000 --out_dir synth_dataset_1k_v3 \
    --snr_min -5 --snr_max 15 --sir_min 15 --sir_max 35 --hard_case_frac 0.8

# 2. Train (checkpoints land in runs/dualnet_v3/; ~20 min CPU for 30 epochs/800 scenes)
python train_sonar_model.py --dataset synth_dataset_1k_v3 --epochs 30 \
    --run_name dualnet_v3

# 3. Evaluate (produces all figures in runs/dualnet_v3/eval/ + headline metrics)
python evaluate_v3.py
```

> ⚠️ **Caveat to flag:** README shows these as **command-line flags** (`--n_samples`,
> `--dataset`, etc.), but the committed code is actually driven by the **`__main__` config
> blocks** at the bottom of each script (edit-the-constants style), **not** an argparse
> CLI. To reproduce, the practical path is to **edit the `CFG`/parameter block** in each
> file (dataset path, sizes, epochs, `out_dir`) and run `python <file>.py`. If someone runs
> the README commands verbatim and the flags are ignored/error, that's why. (`evaluate_v3.py`
> additionally expects all three dataset folders v1/v2/v3 present for §6.)

---

## 10. Honest limitations & "what's next" (from APPROACH.md)

- **Synthetic only.** Everything is simulated. The single biggest open question is whether
  the synthetic physics is faithful enough to transfer to **real recorded sonar** — never
  tested here. The simulator was deliberately built modular so a real impulse-response
  model could be swapped in without changing the network.
- **T2 not attempted:** distinguishing 1 vs 2 boats when the intensity difference is only
  **3–5 dB** (SIR ≈ 20 dB at the elements, ~7 dB at the beamformer output). There the
  sidelobe-suppression argument breaks down — you'd need genuine spectral separation or
  better angular resolution.
- **Proposed extension:** replace the **fixed DAS** beamformer with a **learned spatial
  filter** (e.g. an MVDR-style layer) whose weights train jointly with the CNN — capturing
  angular structure that plain DAS discards.

---

## 11. Quick reference — "where is X?"

| Question | File · symbol / lines |
|---|---|
| The plane-wave physics equation | `sonar_simulator.py:201` (docstring), `propagate_source` `:336` |
| Steering vector (per-sensor phase) | `sonar_simulator.py:223` |
| Sidelobe-geometry math | `lobe_offsets_deg` `sonar_simulator.py:243` |
| How 1-vs-2 boats + difficulty are sampled | `_sample_scene` `sonar_simulator.py:475` |
| The 1D vs 2D input construction | `generate_one` `sonar_simulator.py:544` |
| The 10× faster 2D beam-sweep | `welch_beam_sweep` `sonar_simulator.py:391` |
| The settings that built the real dataset | `__main__` block `sonar_simulator.py:782` |
| The critical normalisation fix | `log_minmax_fixed` + comment `train_sonar_model.py:100`–`140` |
| The model architecture | `Branch1D` `:211`, `Branch2D` `:236`, `DualBranchNet` `:267` |
| The training loop / checkpointing | `fit` `train_sonar_model.py:356` |
| The validation report / confusion matrix | `final_report` `train_sonar_model.py:433` |
| PR/ROC + threshold tuning | `section_2_pr_roc` `evaluate_v3.py:136` |
| T1 recall-by-SIR (the headline figure) | `section_3_t1_recall` `evaluate_v3.py:214` |
| Failure-region heatmap | `section_4_heatmap` `evaluate_v3.py:265` |
| Cross-dataset robustness | `section_6_cross_dataset` `evaluate_v3.py:346` |

---

## 12. If you (the explaining agent) get asked the obvious questions

- **"What does this project actually do?"** → §0 and §1. It detects a hidden quiet boat
  beside a loud boat from sonar array data, by training a CNN to say 1-boat vs 2-boat.
- **"Why is it hard?"** → §1.2–1.3. Sidelobes of the loud boat are louder than the quiet
  boat; classical methods assume white noise and fail.
- **"How good is it?"** → §8. 95% accuracy, 0.988 AUC, 88.5% recall in the hardest T1
  regime; fails only where physics says everyone fails.
- **"What's clever about it?"** → the **dual-input design** (§4.4), the **fixed-range
  normalisation insight** (§5.2), and the **10× STFT-reuse optimisation** (§4.5).
- **"What are the weaknesses?"** → §10. Synthetic-only (untested on real data), T2 not
  done, README CLI flags don't match the actual edit-the-config interface (§9).
- **"What's the difference between SNR and SIR?"** → §1.5. SNR = target vs noise; SIR =
  loud boat vs quiet boat (higher = harder).
```
