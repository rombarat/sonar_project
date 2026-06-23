"""
Parametrized dataset generator for the coloured-noise experiment.
Usage:  python gen_dataset.py <noise_type> <out_dir> [n_samples] [seed]

Reproduces the v3 scene configuration EXACTLY (100-element ULA, SIR 15-35 dB,
SNR -5..15 dB, 80% hard cases, identical Welch settings) and changes ONE thing:
the ambient-noise colour. The same synthetic source pool (data/sources) is used
for every run, so noise colour is the only variable across datasets.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

from sonar_simulator import (SonarSimulator, SimConfig, ArrayParams,
                             NoiseParams, WelchParams)

HERE = Path(__file__).resolve().parent


def main():
    noise_type = sys.argv[1] if len(sys.argv) > 1 else "WGN"
    out_dir    = HERE / (sys.argv[2] if len(sys.argv) > 2 else f"ds_{noise_type}")
    n_samples  = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    seed       = int(sys.argv[4]) if len(sys.argv) > 4 else 11

    cfg = SimConfig(
        array_params  = ArrayParams(num_elements=100, spacing=0.5,
                                    sound_speed=1500.0, design_freq_hz=1500.0),
        target_counts = (1, 2),
        sir_range_db  = (15.0, 35.0),
        p_hard_case   = 0.80,
        hard_case_min_sep_deg = 0.1,
        hard_case_max_sep_deg = 1.5,
        easy_min_sep_deg = 20.0,
        easy_max_sep_deg = 60.0,
        min_inter_target_sep_deg = 0.1,
        noise_params  = NoiseParams(noise_type=noise_type, snr_range_db=(-5.0, 15.0)),
        welch_params  = WelchParams(window="hann", nperseg=1024, noverlap=768),
        steering_error_deg = 0.5,
        fs = 16000, duration_s = 3.0, scan_angle_step_deg = 1.0,
        # ---- physics hardening: imperfect true array + multipath ----
        enable_hardening = True,
    )

    sim = SonarSimulator(cfg=cfg, rng=np.random.default_rng(seed))
    print(f"[gen] noise={noise_type}  out={out_dir}  n={n_samples}  seed={seed}",
          flush=True)
    csv_path = sim.run_batch(
        n_samples = n_samples,
        wav_dir   = HERE / "data" / "sources",
        out_dir   = out_dir,
        progress  = True,
        n_qa_plots = 10,          # only a handful of QA PNGs to save time
    )
    print(f"[gen DONE] {noise_type} -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
