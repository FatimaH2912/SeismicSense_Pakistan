"""Train the demo AI on DUMMY (synthetic) earthquakes + noise, mixed with the real recorded episodes, then benchmark.
Run:  python backend/train_demo.py      (about 3-4 min on one CPU core; run.py calls it automatically if models/demo_cnn.pt is missing)
Outputs: data/demo/demo_train.npz, data/demo/demo_train_meta.csv, data/demo/sample_waveforms/*.csv, models/demo_cnn.pt, models/demo_eval.json"""
import sys, json, time, pathlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import backend.synth as S
from detector import *            # noqa
from seismicsense.config import PROC, N_FOLDS
from seismicsense.windows import window_labels
SEED = 2024


def rand_scene(rng, quake):
    keys = list(S.NOISES); k = rng.choice([0, 1, 1, 2, 2, 3]); src = list(rng.choice(keys, k, replace=False)) if k else []
    kind = rng.choice(list(S.QUAKES)) if quake else None
    for _ in range(6):                                   # keep quakes at least marginally detectable (SNR >= -6 dB)
        db = rng.uniform(0, 28); r = S.simulate(kind, src, rng, onset=rng.uniform(4, 8), strength=float(np.exp(rng.normal(0, .5))), noise_db=db)
        if not quake or r["snr_db"] >= -6: break
    return kind, src, db, r


def gen_dataset(n, rng):
    X, y, p, meta = [], [], [], []
    for i in range(n):
        q = i % 2 == 0; kind, src, db, r = rand_scene(rng, q)
        X.append(r["x"].astype(np.float32)); y.append(r["truth"]); p.append(int(r["p_time"] * FS) if q else -1)
        meta.append(dict(id=i, quake=kind or "none", noises="+".join(src) or "ambient_only", noise_db=round(db, 1), snr_db=None if r["snr_db"] is None else round(r["snr_db"], 1)))
    return np.stack(X), np.array(y), np.array(p), pd.DataFrame(meta)


def metrics(res):
    tp = sum(r["truth"] and r["status"] == "detected" for r in res); fn = sum(r["truth"] and r["status"] == "missed" for r in res)
    fpn = sum((not r["truth"]) and r["status"] == "false_alarm" for r in res); fpe = sum(bool(r["truth"] and r["early"]) for r in res)
    nn = sum(not r["truth"] for r in res); ne = sum(r["truth"] for r in res); fp = fpn + fpe
    lat = [r["latency"] for r in res if r["truth"] and r["status"] == "detected"]
    return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 3), recall=round(tp / max(ne, 1), 3), false_alarm_rate=round(fpn / max(nn, 1), 3),
                latency_s=round(float(np.median(lat)), 2) if lat else None)


def run_one(kind, src, db, rng, strength=1.0):
    r = S.simulate(kind, src, rng, onset=rng.uniform(4, 8), strength=strength, noise_db=db); a = analyze(r["x"], r["p_time"])
    return r, {m: dict(truth=a["truth"], status=a[m]["status"], latency=a[m]["latency"], early=bool(a[m]["early_alerts"])) for m in ("stalta", "cnn")}


def main():
    t0 = time.time(); rng = np.random.RandomState(SEED)
    # ---- 1. dummy dataset ---------------------------------------------------------------
    X, y, p, meta = gen_dataset(2400, rng)
    out = ROOT / "data" / "demo"; (out / "sample_waveforms").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "demo_train.npz", X=X, y=y, p_idx=p); meta.to_csv(out / "demo_train_meta.csv", index=False)
    print(f"dummy dataset: {len(y)} episodes ({y.sum()} quakes / {(1-y).sum()} noise) {time.time()-t0:.0f}s")
    # ---- 2. add REAL recorded episodes to the training mix ---------------------------------
    d = np.load(PROC / "episodes.npz", allow_pickle=True); Xall = np.concatenate([X, d["X"]]); yall = np.concatenate([y, d["y"]]); pall = np.concatenate([p, d["p_idx"]])
    Xf = bandpass(Xall); W = make_windows(Xf); lab = window_labels(yall, pall)
    W, lab = W.reshape(-1, W.shape[-1]), lab.reshape(-1); keep = lab >= 0
    pos = np.where(lab == 1)[0]; neg = np.where(lab == 0)[0]; neg = rng.choice(neg, min(len(neg), 3 * len(pos)), replace=False); idx = np.concatenate([pos, neg])
    print(f"training windows: {len(pos)} quake / {len(neg)} background")
    cnn = CNN1D(epochs=5).fit(W[idx], lab[idx]); MODEL_PATH.parent.mkdir(exist_ok=True)
    import torch; torch.save(cnn.state_dict(), MODEL_PATH); print(f"trained in {time.time()-t0:.0f}s")
    globals()["_model"] = None
    # ---- 3. held-out benchmark on fresh synthetic scenes ---------------------------------------
    rng = np.random.RandomState(SEED + 1); ev = {"note": "Synthetic held-out scenes (new random seeds). Demo benchmark only - not real-world performance."}
    ev["by_quake"] = []
    for k in S.QUAKES:
        rs = [run_one(k, list(rng.choice(list(S.NOISES), 1)), 10, rng)[1] for _ in range(50)]
        row = dict(type=k, label=S.QUAKES[k]["label"])
        for m in ("cnn", "stalta"):
            det = [r[m] for r in rs]; ok = [r["latency"] for r in det if r["status"] == "detected"]
            row[m] = dict(detect_rate=round(float(np.mean([r["status"] == "detected" for r in det])), 3), latency_s=round(float(np.median(ok)), 2) if ok else None)
        ev["by_quake"].append(row)
    ev["by_noise"] = []
    for k in [None] + list(S.NOISES):
        rs = [run_one(None, [k] if k else [], 15, rng)[1] for _ in range(50)]
        ev["by_noise"].append(dict(type=k or "ambient_only", label=S.NOISES[k]["label"] if k else "Ambient noise only", **{m: dict(false_alarm_rate=round(float(np.mean([r[m]["status"] == "false_alarm" for r in rs])), 3)) for m in ("cnn", "stalta")}))
    ev["by_level"] = []
    for db in (0, 10, 20, 28):
        rs = [run_one(rng.choice(list(S.QUAKES)) if i % 2 == 0 else None, list(rng.choice(list(S.NOISES), 1)), db, rng)[1] for i in range(160)]
        ev["by_level"].append(dict(noise_db=db, **{m: metrics([r[m] for r in rs]) for m in ("cnn", "stalta")}))
    json.dump(ev, open(ROOT / "models" / "demo_eval.json", "w"), indent=1)
    # ---- 4. ready-to-use sample CSVs for the live demo ---------------------------------------
    rng = np.random.RandomState(7)
    for name, kind, src, db in [("quake_local_clean", "local_moderate", [], 0), ("quake_local_with_traffic", "local_moderate", ["traffic"], 12), ("quake_hindu_kush_with_drilling", "hindu_kush", ["drilling"], 12),
                                ("noise_traffic_only", None, ["traffic"], 15), ("noise_quarry_blast", None, ["blast"], 15), ("noise_machinery", None, ["machinery"], 15)]:
        r = S.simulate(kind, src, rng, onset=5.0, strength=1.0, noise_db=db); pd.DataFrame({"amplitude": r["x"].round(4)}).to_csv(out / "sample_waveforms" / f"{name}.csv", index=False)
    print("benchmark:", json.dumps(ev["by_level"])); print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
