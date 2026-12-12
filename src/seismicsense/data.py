"""Load the REAL waveform sources and build the episode dataset.

Sources (all real, openly licensed, see data/DATA_SOURCES.md):
  * PhaseNet training records  - 154 labelled local earthquakes (NCEDC/Geysers/etc.), P at sample 3000, 100 Hz
  * STEAD sample (EQTransformer repo) - 100 labelled local earthquakes, station TA.109C
  * Continuous CI.CLC / CI.CCC, 2019-07-04 (Ridgecrest sequence) - the first 30 min before the M6.4 are real ambient noise
"""
import json
import numpy as np
from .config import *


def load_phasenet():
    d = np.load(RAW / "phasenet" / "phasenet_train_Z.npz", allow_pickle=True)
    Z, meta = d["Z"], json.loads(str(d["meta"]))
    return [dict(id=m["file"], source="phasenet", net=m["net"], sta=m["station"], z=Z[i], p=m["itp"]) for i, m in enumerate(meta)]


def load_stead():
    import h5py, pandas as pd
    df = pd.read_csv(RAW / "stead_sample" / "100samples.csv")
    out = []
    with h5py.File(RAW / "stead_sample" / "100samples.hdf5", "r") as f:
        for _, r in df.iterrows():
            x = f["data"][r.trace_name][:, 2].astype(np.float32)      # STEAD order E,N,Z
            out.append(dict(id=r.trace_name, source="stead", net=r.network_code, sta=r.receiver_code, z=x, p=int(r.p_arrival_sample),
                            mag=float(r.source_magnitude), dist_km=float(r.source_distance_km), depth=float(r.source_depth_km),
                            lat=float(r.source_latitude), lon=float(r.source_longitude)))
    return out


def load_continuous(station, comp="Z", t0=0, t1=None):
    """Real continuous 100 Hz stream (ObsPy). Returns (array, starttime)."""
    from obspy import read
    st = read(str(RAW / "continuous" / f"{station}.mseed"), format="MSEED").select(channel=f"*{comp}")
    tr = st[0]
    x = tr.data.astype(np.float32)
    return x[t0:t1], tr.stats.starttime


def build_episodes():
    """Returns dict with X (n,2000) RAW vertical-component episodes, y, p_idx, group, source, id."""
    X, y, pidx, grp, src, ids = [], [], [], [], [], []
    for rec in load_phasenet() + load_stead():
        s = rec["p"] - P_IDX
        X.append(rec["z"][s:s + EP_LEN]); y.append(1); pidx.append(P_IDX); grp.append(f"ev_{rec['id']}"); src.append(rec["source"]); ids.append(rec["id"])
    for rec in load_phasenet():                      # real pre-event noise: 2 overlapping 20-s windows from the 30 s before P
        for k, s in enumerate((0, 900)):
            X.append(rec["z"][s:s + EP_LEN]); y.append(0); pidx.append(-1); grp.append(f"ev_{rec['id']}"); src.append("phasenet_noise"); ids.append(f"{rec['id']}#n{k}")
    for sta in ("CLC", "CCC"):                       # real continuous noise: 16:59:59 -> 17:29:59 (before the Ridgecrest M6.4)
        z, _ = load_continuous(sta, t1=1800 * FS)
        for b in range(1800 // 20):
            X.append(z[b * EP_LEN:(b + 1) * EP_LEN]); y.append(0); pidx.append(-1); grp.append(f"cont_{sta}_{b // 3}"); src.append("continuous_noise"); ids.append(f"{sta}_blk{b}")
    X = np.stack(X).astype(np.float32)
    return dict(X=X, y=np.array(y), p_idx=np.array(pidx), group=np.array(grp), source=np.array(src), id=np.array(ids))


def group_folds(groups, y, n_folds=N_FOLDS, seed=SEED):
    """Group-aware folds: all episodes cut from the same record/time block stay together (no leakage)."""
    rng = np.random.RandomState(seed)
    ug = np.unique(groups); rng.shuffle(ug)
    fold_of = {g: i % n_folds for i, g in enumerate(ug)}
    return np.array([fold_of[g] for g in groups])
