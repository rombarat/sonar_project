# Experiment — Colored (Ocean-Ambient) Noise vs. White Noise

> **Question:** The original model was trained and tested with **White Gaussian Noise
> (WGN)**, which is *not* what a real hydrophone array hears. What happens to the
> quiet-vessel detector under **physically realistic ocean ambient noise**?
>
> **Answer (short):** A model trained on white noise **collapses to chance accuracy** on
> ocean noise at its default threshold (it false-alarms constantly), but its **ranking
> ability survives (AUC ≈ 0.97–0.99)** — the failure is **calibration/normalization**, not
> capacity. **Retraining on the colored noise recovers performance to 94–96%**, and the
> model then degrades *gracefully in the hardest regime* (T1 recall ≈ 0.90, matching the
> original project's real-data 0.885) — i.e. it is genuinely solving the masking problem,
> not exploiting a shortcut.

---

## 1. What was changed (and what was held fixed)

The ambient-noise **color** is the variable of interest. Everything else — the 100-element
ULA, SIR 15–35 dB, SNR −5…+15 dB, 80% hard (≤1.5° separation) cases, the network, and the
training recipe — is identical, and the **same source clips** are used across all datasets.

### The noise models (research-grounded)
Real ocean ambient noise is strongly **colored**, documented for decades by the **Wenz
curves (Wenz 1962)** and **Knudsen spectra (Knudsen et al. 1948)** (see also Urick,
*Principles of Underwater Sound*, 1983; Cato 1976, shallow water). In this simulator's band
(DC–8 kHz, focus ≈ 1500 Hz) two components dominate:

1. **Distant-shipping / traffic noise** — a hump in the ~20–200 Hz region.
2. **Wind/wave-driven "Knudsen" noise** — dominant from ~200 Hz up, falling at the
   well-documented **≈ −17 dB/decade** (PSD ∝ f^−1.7).

Two presets in `sonar_simulator.py` (`ocean_deep` / `ocean_shallow`), verified by measuring
the Welch slope of the generated noise:

```
WGN            slope =   0.0 dB/decade   (flat — correct)
ocean_deep     slope = -16.8 dB/decade   (matches Knudsen/Wenz −17 dB/dec)
ocean_shallow  slope = -11.6 dB/decade   (gentler, flatter coastal spectrum)
```

(`experiment_colored/noise_spectra.png` overlays the three spectra.)

---

## 2. Two methodology fixes that were needed to make the result honest

The experiment went through two important corrections. **Both matter scientifically and are
part of the contribution** — the first two attempts produced a *suspiciously high* 98%
accuracy that turned out to be the model exploiting shortcuts rather than solving the task.

### Fix 1 — remove the tonal-counting shortcut (sources)
The repo's original real `.wav` recordings are gitignored and absent, so source clips had to
be **synthesized** (`make_sources.py`). A first version gave each clip distinct propeller /
machinery **tonal lines**. That created a giveaway: a 2-vessel scene then had *two families
of tonal lines*, so the classifier detected "two vessels" by counting tones — bypassing the
spatial problem. The fix: **broadband-only sources** (ship cavitation noise, no discrete
tonals), all sharing one spectral envelope with independent realisations, so a 1- and
2-vessel scene are spectrally indistinguishable and only the **spatial structure** tells
them apart. Sources stay mutually uncorrelated (faithful to the original physics).

### Fix 2 — harden the physics (the decisive fix)
Removing tonals was **not enough** — accuracy stayed at 98% with recall still 100% in the
hardest regime. The deeper cause: an **idealized plane-wave simulation is too predictable.**
A single source on a perfect array produces a *mathematically exact* sidelobe pattern, so
the CNN can memorise the one-source fingerprint and flag any deviation — which works even at
high SIR / tight separation because the second source still perturbs the perfect template.

The fix is **domain randomization** (`enable_hardening=True` in `SimConfig`): the *true*
array that RECEIVES the signal is randomly imperfect **per scene**, while DAS still
beamforms with the **nominal ideal** model. The mismatch destroys the fixed template:

| Imperfection | Magnitude | Physical meaning |
|---|---|---|
| Per-element gain error | ±12% | hydrophone amplitude miscalibration |
| Per-element phase error | 15° std | electronic phase drift |
| Array position jitter | 4% of spacing | elements off the ideal ULA grid |
| Multipath (Lloyd's mirror) | ρ≤0.7, ≤2.5 ms, P=0.8 | surface-bounce echo (spectral comb) |

Because the error pattern is **different every scene**, there is no longer a single
one-source template to memorise — the model must rely on genuine spatial structure.

---

## 3. Datasets

Three 500-sample datasets, same scene distribution, same broadband sources, **physics
hardening on**, seed 11:

| Folder | Noise | n | pos/neg |
|---|---|---|---|
| `ds_white_ctrl` | WGN | 500 | ~267 / 233 |
| `ds_ocean_deep` | ocean_deep | 500 | ~234 / 266 |
| `ds_ocean_shallow` | ocean_shallow | 500 | ~234 / 266 |

`ds_white_ctrl` is the **control** (same sources/hardening, white noise) so the effect of
*noise color* is isolated from the source/physics changes.

---

## 4. Results (held-out 20% val split, seed 42)

### (A) Zero-shot — the existing white-noise-trained v3 model, unchanged

| Dataset | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| `white_ctrl` | 0.950 | 0.926 | 0.980 | 0.952 | 0.991 |
| `ocean_deep` | **0.520** | 0.515 | 1.000 | 0.680 | **0.974** |
| `ocean_shallow` | **0.520** | 0.515 | 1.000 | 0.680 | **0.990** |

### (B) Retrained — a fresh model trained on each dataset

| Dataset | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| `white_ctrl` | 0.980 | 0.980 | 0.980 | 0.980 | 0.993 |
| `ocean_deep` | **0.960** | 0.980 | 0.941 | 0.960 | 0.996 |
| `ocean_shallow` | **0.940** | 0.941 | 0.941 | 0.941 | 0.986 |

### (C) Honesty check — recall by difficulty (the key result)

Recall by SIR bin (left = easy, right = hardest masking), retrained models:

| Dataset | 15–19 | 19–23 | 23–27 | 27–31 | 31–35 | **T1 (SIR≥23)** |
|---|---|---|---|---|---|---|
| `ocean_deep` | 1.00 | 1.00 | 1.00 | 0.90 | **0.83** | **0.897** |
| `ocean_shallow` | 1.00 | 1.00 | 1.00 | 0.90 | **0.83** | **0.897** |
| `white_ctrl` | 1.00 | 1.00 | 1.00 | 0.91 | 1.00 | 0.969 |

| Metric | ocean (hardened) | Original v3 (real recordings) |
|---|---|---|
| T1 recall (SIR≥23) | **0.897** | 0.885 |
| Hardest corner (tight ≤1.5° & SIR≥27) | **0.941** | — |
| Tight ≤1.5° recall | 0.977 | — |

**Recall now decreases monotonically as masking gets harder** — the physically correct
behaviour, and the hardest-corner recall is no longer a suspicious 1.000. Our T1 recall
(0.897) essentially matches the original project's real-data figure (0.885): the hardened
simulation reproduces the genuine difficulty.

(`experiment_colored/metrics_comparison.png`, `results.csv`; reproduce the breakdown with
`python breakdown.py`.)

---

## 5. Interpretation

1. **The control validates the experiment.** The v3 model scores 0.95 on the white control
   (matching its original 0.95), so the collapse on ocean noise is caused by **noise color**,
   not the source/physics changes.
2. **White-trained model collapses on ocean noise** (0.52). Recall = 1.0 with precision ≈ 0.5
   → it false-alarms on everything: the colored noise's rising low-frequency energy plus the
   fixed white-tuned normalization shifts the input and the 0.5 threshold becomes meaningless.
3. **But discrimination survives** (AUC ≈ 0.97–0.99) — the failure is calibration, not
   capacity.
4. **Retraining recovers performance** to 0.94–0.96 — and now, critically, the model
   **degrades gracefully in the hard regime** (T1 ≈ 0.90), proving it solves the actual
   sidelobe-masking problem rather than a shortcut.
5. **Deep vs shallow.** Both recover to ~0.94–0.96 with identical hard-regime behaviour;
   shallow is marginally harder overall, consistent with its more energetic spectrum.

---

## 6. Takeaways / how to improve robustness

- **Noise pre-whitening** instead of the global fixed-range dB normalization (estimate the
  ambient spectrum and divide it out) — directly fixes the zero-shot collapse.
- **Output calibration + Neyman-Pearson threshold** so one threshold transfers across
  conditions and the operating point targets a fixed false-alarm rate.
- **Mixed-noise / domain-randomized training**: one model on a random mix of
  white/pink/brown/deep/shallow — a single noise-agnostic detector.
- **(Ceiling-raisers)** feed the spatial covariance matrix (classical sufficient statistic
  for source counting) and/or a learned MVDR-style beamformer front-end.

---

## 7. Files produced by this experiment

```
sonar_simulator.py            ← MODIFIED: ocean noise types (_wenz_deep/shallow_psd)
                                 + physics hardening (array errors + multipath)
make_sources.py               ← NEW: broadband (tonal-free) vessel source clips
gen_dataset.py                ← NEW: parametrized generator (noise type; hardening on)
train_on.py                   ← NEW: parametrized trainer (v3 recipe, any dataset)
compare_results.py            ← NEW: zero-shot + retrained metrics + figures
breakdown.py                  ← NEW: difficulty (SIR × separation) honesty check

data/sources/vessel_*.wav     ← 14 synthetic broadband vessel clips
ds_white_ctrl / ds_ocean_deep / ds_ocean_shallow   ← 500-sample datasets (gitignored)
runs/dualnet_{white,deep,shallow}/                 ← retrained models
experiment_colored/
    noise_spectra.png         ← the three ambient spectra overlaid
    metrics_comparison.png    ← zero-shot vs retrained, by noise type
    results.csv               ← all numbers
```

## 8. How to reproduce

```bash
python make_sources.py                                  # broadband vessel clips
python gen_dataset.py WGN           ds_white_ctrl    500 11    # hardening on by default
python gen_dataset.py ocean_deep    ds_ocean_deep    500 11
python gen_dataset.py ocean_shallow ds_ocean_shallow 500 11
python train_on.py ds_white_ctrl    runs/dualnet_white   30
python train_on.py ds_ocean_deep    runs/dualnet_deep    30
python train_on.py ds_ocean_shallow runs/dualnet_shallow 30
python compare_results.py                               # tables + figures
python breakdown.py                                     # difficulty / honesty check
```
