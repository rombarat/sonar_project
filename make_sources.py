"""
Synthetic vessel source-clip generator  (BROADBAND, shortcut-free)
==================================================================
The original project drove `sonar_simulator.py` with real .wav recordings stored
in a (gitignored) `data/` folder. Those recordings are not in the repository, so
this script manufactures a small library of *vessel-like* source signals.

IMPORTANT — why these are broadband-only (no discrete tonals):
---------------------------------------------------------------
An earlier version of this generator gave every clip its own distinct propeller /
machinery TONAL lines. That accidentally created a giveaway: a 2-vessel scene then
contained *two different families of tonal lines*, so the classifier could detect
"two vessels" by counting tonal families — completely bypassing the hard problem
(resolving a quiet vessel buried in the loud one's SIDELOBES at <1.5° separation).
A difficulty breakdown exposed it: recall was 100% in the hardest tight-separation,
high-SIR corner — physically backwards.

The fix: SHIP-LIKE BROADBAND NOISE ONLY, with the *same* spectral envelope for
every clip and independent noise realisations. Now:
  • a 1-vessel and a 2-vessel scene look statistically identical in spectrum;
  • the ONLY way to tell them apart is the spatial (angle) structure of the
    beamformed field — exactly the masking problem the project is about;
  • sources remain mutually UNCORRELATED (faithful to the original physics —
    independent realisations, not the same waveform reused).

This mirrors real vessel radiated noise, which is dominated by broadband
propeller-cavitation noise.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

FS         = 16000
DURATION_S = 4.0           # a touch longer than the 3 s the simulator slices
N_CLIPS    = 14
SEED       = 2024
OUT_DIR    = Path(__file__).resolve().parent / "data" / "sources"

# Shared ship-radiated-noise envelope (identical for every clip, so there is no
# per-clip spectral signature to exploit). Cavitation noise rises to a broad
# low-frequency peak then rolls off — modelled here as a band-pass shape.
_PEAK_HZ   = 250.0         # broad cavitation peak
_LOW_HZ    = 40.0          # high-pass corner (below this, little radiated power)
_ROLLOFF   = 1.3           # high-frequency decay exponent (PSD ~ f^-ROLLOFF)


def _ship_envelope(n_t: int) -> np.ndarray:
    """sqrt(PSD) envelope in the rFFT domain — shared by all clips."""
    f   = np.fft.rfftfreq(n_t, 1.0 / FS).astype(np.float64)
    f1  = np.maximum(f, 1.0)
    # high-pass (×) low-frequency build-up, then power-law roll-off above the peak
    hp   = (f1 / _LOW_HZ) ** 2 / (1.0 + (f1 / _LOW_HZ) ** 2)      # 2nd-order HP
    roll = 1.0 / (1.0 + (f1 / _PEAK_HZ) ** _ROLLOFF)             # gentle LP/roll
    psd  = hp * roll
    psd[0] = 0.0
    return np.sqrt(psd)


def _vessel_clip(rng: np.random.Generator, amp_env: np.ndarray, n_t: int) -> np.ndarray:
    """One independent broadband realisation of the shared ship envelope."""
    re   = rng.standard_normal(amp_env.shape[0])
    im   = rng.standard_normal(amp_env.shape[0])
    spec = (re + 1j * im) * amp_env
    spec[0] = 0.0
    if n_t % 2 == 0:
        spec[-1] = spec[-1].real
    x = np.fft.irfft(spec, n=n_t)

    # mild slow amplitude "swish" (broadband AM — adds no discrete tones)
    t   = np.arange(n_t) / FS
    swish_hz = float(rng.uniform(1.5, 4.0))
    x  *= 1.0 + 0.15 * np.sin(2 * math.pi * swish_hz * t + rng.uniform(0, 2*math.pi))

    x /= np.std(x) + 1e-9
    return x.astype(np.float32)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng   = np.random.default_rng(SEED)
    n_t   = int(FS * DURATION_S)
    env   = _ship_envelope(n_t)
    for i in range(N_CLIPS):
        x    = _vessel_clip(rng, env, n_t)
        peak = float(np.max(np.abs(x)) + 1e-12)
        x16  = (np.clip(x / peak * 0.95, -1.0, 1.0) * 32767.0).astype(np.int16)
        wavfile.write(str(OUT_DIR / f"vessel_{i:02d}.wav"), FS, x16)
    print(f"[OK] wrote {N_CLIPS} broadband (tonal-free) vessel clips to {OUT_DIR}")


if __name__ == "__main__":
    main()
