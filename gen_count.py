"""
Dataset generator for the VESSEL-COUNTING task (1 / 2 / 3 vessels) with the
suspected/quiet vessel placed anywhere within 5 deg of the loud one.

Usage:  python gen_count.py <noise_type> <out_dir> [n_samples] [seed]

Difference vs gen_dataset.py (the binary 1-vs-2 task at <=1.5 deg):
  • target_counts = (1, 2, 3)            -> multi-class count label
  • hard_case_max_sep_deg = 5.0          -> quiet vessels within 0.1-5 deg.
    Rationale: a sidelobe of the loud vessel can fall far from its main lobe and
    still sit on a quiet vessel's bearing, so "is there really a vessel at this
    5 deg bearing, or just a sidelobe of the big one?" is a genuine detection
    question — not trivially resolvable.
Physics hardening (imperfect array + multipath) stays ON.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

from sonar_simulator import (SonarSimulator, SimConfig, ArrayParams,
                             NoiseParams, WelchParams)

HERE = Path(__file__).resolve().parent


def main():
    noise_type = sys.argv[1] if len(sys.argv) > 1 else "ocean_deep"
    out_dir    = HERE / (sys.argv[2] if len(sys.argv) > 2 else f"dsc_{noise_type}")
    n_samples  = int(sys.argv[3]) if len(sys.argv) > 3 else 500
    seed       = int(sys.argv[4]) if len(sys.argv) > 4 else 11

    cfg = SimConfig(
        array_params  = ArrayParams(num_elements=100, spacing=0.5,
                                    sound_speed=1500.0, design_freq_hz=1500.0),
        target_counts = (1, 2, 3),                 # <-- count: 1 / 2 / 3 vessels
        sir_range_db  = (15.0, 35.0),
        p_hard_case   = 0.80,
        hard_case_min_sep_deg = 0.1,
        hard_case_max_sep_deg = 5.0,               # <-- suspected vessel within 5 deg
        easy_min_sep_deg = 20.0,
        easy_max_sep_deg = 60.0,
        min_inter_target_sep_deg = 0.1,
        noise_params  = NoiseParams(noise_type=noise_type, snr_range_db=(-5.0, 15.0)),
        welch_params  = WelchParams(window="hann", nperseg=1024, noverlap=768),
        steering_error_deg = 0.5,
        fs = 16000, duration_s = 3.0, scan_angle_step_deg = 1.0,
        enable_hardening = True,
    )

    sim = SonarSimulator(cfg=cfg, rng=np.random.default_rng(seed))
    print(f"[gen-count] noise={noise_type} out={out_dir} n={n_samples} "
          f"counts={cfg.target_counts} max_sep={cfg.hard_case_max_sep_deg}deg", flush=True)
    csv_path = sim.run_batch(n_samples=n_samples,
                             wav_dir=HERE / "data" / "sources",
                             out_dir=out_dir, progress=True, n_qa_plots=10)
    print(f"[gen-count DONE] {noise_type} -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
