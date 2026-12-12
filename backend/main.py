"""SeismicSense Pakistan - backend (FastAPI). Serves the JSON API and the static frontend/ folder.
Start the whole project with:  python run.py"""
import os, json, time, pathlib
import numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy import create_engine, Column, Integer, Float, String, Date, DateTime, func
from sqlalchemy.orm import declarative_base, sessionmaker
import backend.synth as S
from detector import analyze, ROOT, bandpass, FS
from seismicsense.preprocess import noise_level

engine = create_engine(os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'backend' / 'seismicsense.db'}"))   # set DATABASE_URL for PostgreSQL
Base = declarative_base(); Session = sessionmaker(engine)

class Earthquake(Base):
    __tablename__ = "earthquakes"; id = Column(Integer, primary_key=True); event_date = Column(Date); location = Column(String); province = Column(String)
    latitude = Column(Float); longitude = Column(Float); magnitude = Column(Float); deaths = Column(Integer); source = Column(String)
class Run(Base):
    __tablename__ = "runs"; id = Column(Integer, primary_key=True); ts = Column(DateTime, server_default=func.now()); scenario = Column(String); noises = Column(String); noise_db = Column(Float)
    snr_db = Column(Float); cnn_status = Column(String); cnn_latency = Column(Float); stalta_status = Column(String); stalta_latency = Column(Float); cnn_ms = Column(Float)
Base.metadata.create_all(engine)
with Session() as s:
    if not s.query(Earthquake).count():
        for r in pd.read_csv(ROOT / "data/pakistan_catalog.csv").itertuples():
            s.add(Earthquake(event_date=pd.to_datetime(r.date).date(), location=r.locality, province=r.province, latitude=r.lat_approx, longitude=r.lon_approx, magnitude=r.magnitude_mw, deaths=int(r.deaths), source=r.source))
        s.commit()

PRESETS = [
    dict(name="Quiet night, local M4.5", quake="local_moderate", noises=[], noise_db=0, strength=1),
    dict(name="Quake during heavy traffic", quake="local_moderate", noises=["traffic"], noise_db=14, strength=1),
    dict(name="Quake under drilling + generator", quake="hindu_kush", noises=["drilling", "machinery"], noise_db=14, strength=1),
    dict(name="FALSE-ALARM TEST: quarry blast", quake="none", noises=["blast"], noise_db=15, strength=1),
    dict(name="FALSE-ALARM TEST: train + traffic", quake="none", noises=["train", "traffic"], noise_db=15, strength=1),
    dict(name="Hard case: distant great quake", quake="teleseismic", noises=["wind"], noise_db=5, strength=1),
    dict(name="Strong quake in a storm", quake="strong_near", noises=["rain", "wind", "electrical"], noise_db=20, strength=1),
    dict(name="Micro-quake swarm in the city", quake="swarm", noises=["traffic", "footsteps"], noise_db=10, strength=1),
    dict(name="Real recorded quake + traffic", quake="real", noises=["traffic"], noise_db=12, strength=1),
]

app = FastAPI(title="SeismicSense Pakistan - research prototype (not a prediction or warning system)")

class Sim(BaseModel):
    quake: str = "local_moderate"       # key of synth.QUAKES, "none" (noise only) or "real" (recorded event from the dataset)
    strength: float = 1.0
    onset: float = 5.0
    noises: list[str] = []
    noise_db: float = 10.0
    seed: int | None = None
class Samples(BaseModel):
    samples: list[float]

_real = {}
def real_events():
    if "X" not in _real:
        d = np.load(ROOT / "data/processed/episodes.npz", allow_pickle=True); k = d["y"] == 1; _real["X"], _real["id"] = d["X"][k], d["id"][k]
    return _real["X"], _real["id"]

def log_run(name, noises, db, res):
    with Session() as s:
        s.add(Run(scenario=name, noises=",".join(noises), noise_db=db, snr_db=res.get("snr_db"), cnn_status=res["cnn"]["status"], cnn_latency=res["cnn"]["latency"],
                  stalta_status=res["stalta"]["status"], stalta_latency=res["stalta"]["latency"], cnn_ms=res["cnn"]["compute_ms"])); s.commit()

@app.get("/api/catalog")
def catalog():
    return dict(quakes=[dict(key=k, label=v["label"], desc=v["desc"]) for k, v in S.QUAKES.items()] + [dict(key="real", label="Real recorded earthquake (California dataset)", desc="Random real record; onset fixed at 4 s."), dict(key="none", label="No earthquake (noise only)", desc="Tests false alarms.")],
                noises=[dict(key=k, label=v["label"], icon=v["icon"], desc=v["desc"]) for k, v in S.NOISES.items()], presets=PRESETS)

@app.post("/api/simulate")
def simulate(p: Sim):
    t0 = time.perf_counter(); seed = p.seed if p.seed is not None else int(time.time() * 1000) % 2**31; rng = np.random.RandomState(seed)
    bad = [n for n in p.noises if n not in S.NOISES]
    if bad or (p.quake not in S.QUAKES and p.quake not in ("none", "real")): raise HTTPException(400, f"unknown option {bad or p.quake}")
    if p.quake == "real":
        X, ids = real_events(); i = rng.randint(len(X)); x = X[i].astype(np.float64); sigma = float(noise_level(bandpass(X[i][None].astype(np.float32)))[0])
        add = S.make_noise(p.noises, rng, p.noise_db, sigma)[1]; x = x + add; p_time, s_time, snr = 4.0, None, None
        label = f"Real recorded earthquake ({ids[i]})"
    else:
        kind = None if p.quake == "none" else p.quake
        r = S.simulate(kind, p.noises, rng, onset=float(np.clip(p.onset, 4, 12)), strength=p.strength, noise_db=p.noise_db)
        x, p_time, s_time, snr = r["x"], r["p_time"], r["s_time"], r["snr_db"]; label = S.QUAKES[kind]["label"] if kind else "No earthquake (noise only)"
    res = analyze(x, p_time, s_time, extra=dict(snr_db=snr, scenario=label, seed=seed, noises=p.noises, noise_db=p.noise_db))
    res["server_ms"] = round((time.perf_counter() - t0) * 1e3, 1); log_run(label, p.noises, p.noise_db, res); return res

@app.post("/api/analyze")
def analyze_upload(s: Samples):
    if len(s.samples) < 600: raise HTTPException(400, "need at least 600 samples (6 s at 100 Hz); 2000 recommended, first 3.5 s should be background")
    res = analyze(s.samples, None, None, extra=dict(snr_db=None, scenario="Uploaded waveform", noises=[], noise_db=None, uploaded=True)); log_run("Uploaded waveform", [], None, res); return res

@app.get("/api/benchmark")
def benchmark():
    out = json.load(open(ROOT / "models" / "demo_eval.json")); p = ROOT / "results" / "metrics_summary.csv"
    out["real_cv"] = pd.read_csv(p).round(3).to_dict("records") if p.exists() else []; return out

@app.get("/api/earthquakes")
def earthquakes():
    with Session() as s: return [dict(date=str(r.event_date), location=r.location, province=r.province, lat=r.latitude, lon=r.longitude, mag=r.magnitude, deaths=r.deaths) for r in s.query(Earthquake).all()]

@app.get("/api/runs")
def runs():
    with Session() as s:
        return [dict(id=r.id, ts=str(r.ts), scenario=r.scenario, noises=r.noises, noise_db=r.noise_db, snr_db=r.snr_db, cnn=r.cnn_status, cnn_latency=r.cnn_latency, stalta=r.stalta_status, stalta_latency=r.stalta_latency, cnn_ms=r.cnn_ms)
                for r in s.query(Run).order_by(Run.id.desc()).limit(50)]

@app.get("/api/health")
def health(): return dict(ok=True)

FRONT = ROOT / "frontend"
@app.get("/")
def index(): return FileResponse(FRONT / "index.html")
app.mount("/", StaticFiles(directory=FRONT), name="static")

# warm-up so the first live alert is not delayed by model loading / first-call overhead
analyze(np.random.RandomState(0).standard_normal(2000), None)
