"""Sliding-window machinery shared by all window-based detectors (RF, SVM, 1D-CNN)."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from .config import *
from .preprocess import noise_level

STARTS = np.arange(0, EP_LEN - WIN + 1, STRIDE)
ENDS = STARTS + WIN                       # sample index of window end
END_T = ENDS / FS                         # seconds


def make_windows(Xf):
    """Xf: (n,EP_LEN) filtered episodes -> normalised windows (n, n_win, WIN) using the causal background-noise estimate."""
    sig = noise_level(Xf)
    w = sliding_window_view(Xf, WIN, axis=1)[:, ::STRIDE, :] / sig[:, None, None]
    return np.ascontiguousarray(w, dtype=np.float32)


def window_labels(y, p_idx):
    """+1 earthquake window, 0 background window, -1 ambiguous (ignored in training)."""
    n = len(y); lab = np.zeros((n, len(ENDS)), np.int8)
    for i in range(n):
        if y[i] == 1:
            p = p_idx[i]
            lab[i] = np.where(ENDS <= p, 0, np.where((ENDS >= p + POS_WIN_END[0] * FS) & (ENDS <= p + POS_WIN_END[1] * FS), 1, -1))
    return lab


def probs_to_trigger(prob, thr=0.5, persist=PERSIST):
    """(n, n_win) probabilities -> boolean 'trigger state' per window (needs `persist` consecutive positives)."""
    pos = prob >= thr
    st = pos.copy()
    for k in range(1, persist):
        st[:, k:] &= pos[:, :-k]; st[:, :k] = False
    return st
