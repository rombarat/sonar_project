"""
Resume an interrupted gen_count.py run WITHOUT redoing the samples already on
disk. Trims the dataset to its last fully-consistent sample (a labels.csv row
whose .npz exists), deletes orphaned .npz/.wav past that point, then generates
only the remaining samples and APPENDS them (same CSV schema as run_batch).

Usage:  python resume_gen.py <noise_type> <out_dir> <n_total> [seed]

The resumed tail uses a fresh RNG stream (exact-seed reproducibility of the tail
is lost), but every sample is drawn from the identical configured distribution,
so the finished dataset is valid and complete.
"""
from __future__ import annotations
import sys, csv
from pathlib import Path
import numpy as np
import pandas as pd

from sonar_simulator import (SonarSimulator, SimConfig, ArrayParams,
                             NoiseParams, WelchParams)

HERE = Path(__file__).resolve().parent


def build_cfg(noise_type: str) -> SimConfig:
    # MUST match gen_count.py exactly.
    return SimConfig(
        array_params  = ArrayParams(num_elements=100, spacing=0.5,
                                    sound_speed=1500.0, design_freq_hz=1500.0),
        target_counts = (1, 2, 3),
        sir_range_db  = (15.0, 35.0),
        p_hard_case   = 0.80,
        hard_case_min_sep_deg = 0.1,
        hard_case_max_sep_deg = 5.0,
        easy_min_sep_deg = 20.0, easy_max_sep_deg = 60.0,
        min_inter_target_sep_deg = 0.1,
        noise_params  = NoiseParams(noise_type=noise_type, snr_range_db=(-5.0, 15.0)),
        welch_params  = WelchParams(window="hann", nperseg=1024, noverlap=768),
        steering_error_deg = 0.5,
        fs = 16000, duration_s = 3.0, scan_angle_step_deg = 1.0,
        enable_hardening = True,
    )


def main():
    noise_type = sys.argv[1]
    out_dir    = HERE / sys.argv[2]
    n_total    = int(sys.argv[3])
    seed       = int(sys.argv[4]) if len(sys.argv) > 4 else 9999

    cfg  = build_cfg(noise_type)
    csv_path = out_dir / "labels.csv"
    df   = pd.read_csv(csv_path)

    # Consistent prefix = rows whose npz actually exists, contiguous from 0.
    start = 0
    for i in range(len(df)):
        if (out_dir / f"psd/sample_{i:06d}.npz").exists():
            start = i + 1
        else:
            break
    print(f"[resume] {out_dir.name}: csv_rows={len(df)} consistent_prefix={start} "
          f"-> generating {start}..{n_total-1}", flush=True)

    # Trim labels.csv to the consistent prefix and drop orphan npz/wav past it.
    df.iloc[:start].to_csv(csv_path, index=False)
    for sub, ext in [("psd", "npz"), ("wav", "wav"), ("plots", "png")]:
        d = out_dir / sub
        if d.exists():
            for p in d.glob("sample_*." + ext):
                sid = int(p.stem.split("_")[1])
                if sid >= start:
                    p.unlink()

    max_tg = int(max(cfg.target_counts))
    fieldnames = ["sample_id", "num_targets"]
    for k in range(max_tg):
        fieldnames += [f"target_{k}_angle_deg", f"target_{k}_sir_db"]
    fieldnames += ["steer_angle_deg", "snr_db", "hard_case", "noise_type",
                   "psd_path", "wav_path", "plot_path"]

    sim  = SonarSimulator(cfg=cfg, rng=np.random.default_rng(seed))
    pool = sim._list_wavs(HERE / "data" / "sources")

    with open(csv_path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        for i in range(start, n_total):
            ex   = sim.generate_one(pool, sample_id=i)
            stem = f"sample_{i:06d}"
            np.savez_compressed(out_dir / "psd" / f"{stem}.npz",
                                psd_1d=ex["psd_1d"], psd_2d=ex["psd_2d"],
                                freqs_1d=ex["freqs_1d"], freqs_2d=ex["freqs_2d"],
                                scan_angles_deg=ex["scan_angles_deg"])
            sim._save_wav(out_dir / "wav" / f"{stem}.wav", ex["ref_hydrophone"])
            sc  = ex["scene"]
            row = {"sample_id": i, "num_targets": sc["num_targets"],
                   "steer_angle_deg": sc["steer_angle_deg"], "snr_db": sc["snr_db"],
                   "hard_case": sc["hard_case"], "noise_type": noise_type,
                   "psd_path": f"psd/{stem}.npz", "wav_path": f"wav/{stem}.wav",
                   "plot_path": ""}
            for k in range(max_tg):
                if k < sc["num_targets"]:
                    row[f"target_{k}_angle_deg"] = sc["angles_deg"][k]
                    row[f"target_{k}_sir_db"]    = sc["sirs_db"][k]
                else:
                    row[f"target_{k}_angle_deg"] = float("nan")
                    row[f"target_{k}_sir_db"]    = float("nan")
            writer.writerow(row)
            if (i + 1) % 10 == 0:
                fh.flush()
                print(f"  {out_dir.name}: {i+1}/{n_total}", flush=True)

    print(f"[resume DONE] {out_dir.name}", flush=True)


if __name__ == "__main__":
    main()
