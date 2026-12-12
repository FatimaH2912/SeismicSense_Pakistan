"""Step 1 - build data/processed/episodes.npz from the REAL raw waveforms. (Member A)"""
import sys, numpy as np; sys.path.insert(0, "src")
from seismicsense.config import *
from seismicsense.data import build_episodes, group_folds
from seismicsense.preprocess import bandpass, noise_level, event_rms
import collections

d = build_episodes(); PROC.mkdir(parents=True, exist_ok=True)
np.savez_compressed(PROC / "episodes.npz", **d)
Xf = bandpass(d["X"]); ev = d["y"] == 1
snr = 20 * np.log10(event_rms(Xf[ev]) / noise_level(Xf[ev]))
print("episodes:", d["X"].shape, "| events:", ev.sum(), "| noise:", (~ev).sum())
print("sources:", dict(collections.Counter(d["source"])))
print("intrinsic SNR of the clean events (dB)  p10/p50/p90 =", np.percentile(snr, [10, 50, 90]).round(1))
f = group_folds(d["group"], d["y"]); print("per-fold (events,noise):", [(int(((f == k) & ev).sum()), int(((f == k) & ~ev).sum())) for k in range(N_FOLDS)])
