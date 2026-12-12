"""Pre-processing: demean -> causal Butterworth band-pass -> noise-level estimate (the 'noise-level estimation' block of the architecture)."""
import numpy as np
from scipy.signal import butter, sosfilt
from .config import *

_SOS = butter(4, BAND, btype="bandpass", fs=FS, output="sos")


def bandpass(x):
    """Causal filter (no look-ahead -> latency numbers are honest). x: (...,n)."""
    x = x - x[..., :FS * 3].mean(-1, keepdims=True)
    return sosfilt(_SOS, x, axis=-1).astype(np.float32)


def noise_level(xf):
    """Background RMS estimated causally from 1.0-3.5 s of each episode (before any P arrival)."""
    a, b = NOISE_EST
    return xf[..., a:b].std(-1) + 1e-9


def event_rms(xf, p=P_IDX):
    return np.sqrt((xf[..., p:p + 10 * FS] ** 2).mean(-1)) + 1e-9
