"""Step 5 - prepare the DEMO dataset for the live presentation.
DEMO DATA = real continuous recording from the USA (CI.CLC, Coso/Ridgecrest, California) on 2019-07-04, NOT Pakistan.
It contains the real Ridgecrest M6.4 main shock (origin 17:33:49 UTC) and aftershocks, so detections are easy to show live.
Output: data/demo/ridgecrest_demo.json (waveform + STA/LTA ratio + 1D-CNN probability, all precomputed, loads offline)."""
import sys, json, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "src")
import numpy as np, torch
from seismicsense.config import *
from seismicsense.data import load_continuous
from seismicsense.preprocess import bandpass
from seismicsense.detectors import sta_lta_ratio, CNN1D
from seismicsense.metrics import rising_edges
from numpy.lib.stride_tricks import sliding_window_view

START_MIN, END_MIN = 31, 39                      # stream starts 16:59:59.998 -> 17:30:59 .. 17:38:59
z, t0 = load_continuous("CLC", t0=START_MIN * 60 * FS, t1=END_MIN * 60 * FS)
x = bandpass(z[None])[0]
ratio = sta_lta_ratio(x[None], sta=1.0, lta=20.0)[0]
# causal background estimate for the CNN: median of the per-second RMS over the preceding 30 s (robust to events)
sec_rms = np.sqrt((x[: len(x) // FS * FS].reshape(-1, FS) ** 2).mean(1))
cnn = CNN1D(); cnn.net.load_state_dict(torch.load(RES / "cnn_aug_fold0.pt")); cnn.net.eval()
ends = np.arange(WIN, len(x) + 1, STRIDE)
bg = np.array([np.median(sec_rms[max(0, e // FS - 30):max(1, e // FS - 3)]) if e // FS > 5 else np.median(sec_rms[:5]) for e in ends]) + 1e-9
W = sliding_window_view(x, WIN)[::STRIDE][:len(ends)] / bg[:, None]
p = cnn.predict_proba(W.astype(np.float32))
state = np.zeros((1, len(p)), bool); pos = p >= 0.5; state[0, 1:] = pos[1:] & pos[:-1]
cnn_tr = [round(float(ends[i] / FS), 1) for i in np.where(rising_edges(state)[0])[0]]
sl_tr = []; last = -10**9
for e in np.where(rising_edges((ratio >= 4.0)[None])[0])[0]:
    if e - last > 5 * FS: sl_tr.append(round(e / FS, 1))
    last = e
D = 5   # display decimation -> 20 Hz
out = dict(label="DEMO DATA - real recording from the USA (CI.CLC, Ridgecrest/Coso, California, 2019-07-04). NOT Pakistan.",
           stream_start_utc=str(t0 + START_MIN * 60), mainshock_origin_utc="2019-07-04T17:33:49Z (M6.4)", fs=FS // D,
           wave=(x[::D] / np.abs(x).max()).round(4).tolist(), ratio=np.clip(ratio[::D], 0, 30).round(2).tolist(),
           cnn_t=(ends / FS).round(2).tolist(), cnn_p=p.round(3).tolist(), stalta_triggers_s=sl_tr, cnn_triggers_s=cnn_tr,
           note="STA/LTA 1 s/20 s thr 4. CNN: noise-augmented weights (fold 0), background = causal rolling median RMS. Triggers are NOT verified against the USGS catalogue.")
json.dump(out, open("data/demo/ridgecrest_demo.json", "w"))
print("start", out["stream_start_utc"], "| dur s", len(x) / FS, "| STA/LTA triggers", sl_tr, "| CNN triggers", cnn_tr, "| size KB", len(json.dumps(out)) // 1000)
