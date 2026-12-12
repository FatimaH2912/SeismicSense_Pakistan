"""Hand-crafted features for Random Forest / SVM (amplitude, energy, statistical, spectral)."""
import numpy as np
from scipy.stats import kurtosis, skew
from .config import *

FEATURE_NAMES = ["log_rms", "log_peak", "crest", "kurtosis", "skew", "zero_cross", "onset_ratio", "late_vs_early",
                 "bp_1_2", "bp_2_4", "bp_4_8", "bp_8_16", "bp_16_20", "centroid", "dom_freq", "spec_entropy", "duration_above2", "log_energy"]


def extract(w):
    """w: (m, WIN) windows already divided by the episode background RMS. Returns (m, 18)."""
    w = np.clip(w.astype(np.float64), -1e5, 1e5)      # float64: 4th moments of strong events overflow float32
    m, n = w.shape
    a = np.abs(w)
    rms = np.sqrt((w ** 2).mean(1)) + 1e-9
    peak = a.max(1)
    f = [np.log10(rms), np.log10(peak + 1e-9), peak / rms, kurtosis(w, axis=1), skew(w, axis=1),
         (np.diff(np.signbit(w), axis=1) != 0).mean(1)]
    q = n // 4
    r_last = np.sqrt((w[:, -q:] ** 2).mean(1)) + 1e-9
    r_first = np.sqrt((w[:, :q] ** 2).mean(1)) + 1e-9
    f += [np.log10(r_last / r_first), np.log10(np.sqrt((w[:, n // 2:] ** 2).mean(1)) / np.sqrt((w[:, :n // 2] ** 2).mean(1)).clip(1e-9) + 1e-9)]
    sp = np.abs(np.fft.rfft(w * np.hanning(n), axis=1)) ** 2
    fr = np.fft.rfftfreq(n, 1 / FS)
    tot = sp.sum(1) + 1e-12
    for lo, hi in [(1, 2), (2, 4), (4, 8), (8, 16), (16, 20)]:
        f.append(np.log10(sp[:, (fr >= lo) & (fr < hi)].sum(1) / tot + 1e-9))
    f.append((sp * fr).sum(1) / tot)
    f.append(fr[sp.argmax(1)])
    p = sp / tot[:, None]
    f.append(-(p * np.log(p + 1e-12)).sum(1))
    f.append((a > 2).mean(1))
    f.append(np.log10((w ** 2).sum(1) + 1e-9))
    return np.clip(np.nan_to_num(np.stack(f, 1)), -1e3, 1e3).astype(np.float32)
