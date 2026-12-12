"""Controlled noise-augmentation engine: adds REAL recorded ambient noise at a target SNR."""
import numpy as np
from .config import *
from .preprocess import bandpass, noise_level, event_rms


def build_noise_pool(X, y, groups, idx):
    """Pool of filtered real-noise segments (one long vector per noise episode) from episodes `idx` only."""
    pool = [bandpass(X[i]) for i in idx if y[i] == 0]
    pool = np.stack([p[2 * FS:] for p in pool])     # drop filter warm-up
    return pool


def draw_noise(pool, rng, n, length=EP_LEN):
    out = np.empty((n, length), np.float32)
    for k in range(n):
        seg = np.concatenate([pool[rng.randint(len(pool))], pool[rng.randint(len(pool))]])   # two real noise records back-to-back
        s = rng.randint(0, seg.shape[0] - length + 1)
        out[k] = seg[s:s + length]
    return out


def make_condition(Xf, y, idx, pool, level, rng):
    """Return noisy filtered episodes for episode indices `idx` at a named noise level.
    Events:  added noise RMS = RMS(event)/10^(SNR/20).
    Noise-only episodes get the same *relative* extra-noise ratio (to their own background) so the noise floor rises equally."""
    snr = NOISE_LEVELS[level]
    out = Xf[idx].copy()
    if snr is None:
        return out
    is_ev = y[idx] == 1
    nz = draw_noise(pool, rng, len(idx))
    nz = nz / (nz.std(-1, keepdims=True) + 1e-9)                # unit-RMS noise
    sig = event_rms(Xf[idx]); bg = noise_level(Xf[idx])
    add_ev = sig / 10 ** (snr / 20)
    rho = add_ev[is_ev] / bg[is_ev]                              # empirical extra-noise / background ratios
    amp = np.where(is_ev, add_ev, bg * rng.choice(rho, size=len(idx)))
    return (out + nz * amp[:, None]).astype(np.float32)
