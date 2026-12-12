"""Detection + alert-timing logic shared by the API and the training/benchmark script."""
import sys, time, pathlib
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seismicsense.config import FS, EP_LEN, EARLY_TOL
from seismicsense.preprocess import bandpass
from seismicsense.detectors import sta_lta_ratio, CNN1D
from seismicsense.windows import make_windows, probs_to_trigger, END_T
from seismicsense.metrics import rising_edges

MODEL_PATH = ROOT / "models" / "demo_cnn.pt"
STALTA_THR = 4.0
_model = None


def model():
    global _model
    if _model is None:
        import torch
        _model = CNN1D(); _model.net.load_state_dict(torch.load(MODEL_PATH)); _model.net.eval()
    return _model


def judge(alert_times, p_time):
    """Turn trigger times into a verdict. Timer = alert_time - P-onset (signal time)."""
    a = [float(t) for t in alert_times]
    if p_time is None:
        return dict(status="false_alarm" if a else "correct_silence", alert_time=a[0] if a else None, latency=None, early_alerts=[])
    early = [t for t in a if t < p_time - EARLY_TOL]; ok = [t for t in a if t >= p_time - EARLY_TOL]
    if ok: return dict(status="detected", alert_time=ok[0], latency=ok[0] - p_time, early_alerts=early)
    return dict(status="missed", alert_time=None, latency=None, early_alerts=early)


def analyze(x_raw, p_time=None, s_time=None, extra=None):
    """x_raw: 2000-sample vertical trace (any units). Runs STA/LTA and the 1D-CNN 'as a stream' and times both."""
    x = np.zeros(EP_LEN, np.float32); n = min(len(x_raw), EP_LEN); x[:n] = np.asarray(x_raw, np.float32)[:n]
    xf = bandpass(x[None])
    t0 = time.perf_counter(); ratio = sta_lta_ratio(xf); st_state = ratio >= STALTA_THR; t1 = time.perf_counter()
    st_alerts = (np.where(rising_edges(st_state)[0])[0] / FS).tolist()
    W = make_windows(xf); t2 = time.perf_counter(); prob = model().predict_proba(W); t3 = time.perf_counter()
    cn_alerts = END_T[np.where(rising_edges(probs_to_trigger(prob))[0])[0]].tolist()
    sc = float(np.abs(xf).max() + 1e-9); d = 2
    out = dict(dt=d / FS, wave=(xf[0, ::d] / sc).round(3).tolist(), ratio=np.clip(ratio[0, ::d], 0, 20).round(2).tolist(),
               win_t=END_T.tolist(), win_prob=prob[0].round(3).tolist(), p_time=p_time, s_time=s_time, truth=int(p_time is not None),
               stalta=dict(judge(st_alerts, p_time), alerts=st_alerts, compute_ms=round((t1 - t0) * 1e3, 2), threshold=STALTA_THR),
               cnn=dict(judge(cn_alerts, p_time), alerts=cn_alerts, compute_ms=round((t3 - t2) * 1e3, 2), per_window_ms=round((t3 - t2) * 1e3 / len(END_T), 3), threshold=0.5,
                        note="alert = end of the 2nd consecutive positive 3-s window (0.5-s hop)"))
    if extra: out.update(extra)
    return out
