"""Synthetic ("dummy") seismograms: earthquake types + environmental noise types.
Vertical component, 100 Hz, 20-s episodes. Amplitudes are in units of the ambient-noise standard deviation (ambient = 1).
These are stochastic *demo* signals (band-limited noise shaped by P/S/coda envelopes), NOT physical simulations."""
import numpy as np

FS, N = 100, 2000
T = np.arange(N) / FS


def band(rng, f1, f2, n=N):
    """Unit-variance band-limited Gaussian noise."""
    X = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / FS)
    m = np.exp(-((np.clip(f1 - f, 0, None) / max(f1 * .3, .1)) ** 2)) * np.exp(-((np.clip(f - f2, 0, None) / (f2 * .3)) ** 2))
    x = np.fft.irfft(X * m, n); return x / (x.std() + 1e-12)


def burst(t0, rise, decay):
    d = T - t0
    return np.where(d > 0, (1 - np.exp(-np.clip(d, 0, None) / rise)) * np.exp(-np.clip(d, 0, None) / decay), 0.0)


def gauss(c, w): return np.exp(-0.5 * ((T - c) / w) ** 2)


# --------------------------------------------------------------------------- EARTHQUAKES
# sp = S-P time (s), fc = dominant band (Hz), dur = coda duration scale (s), amp = peak amplitude / ambient sigma
QUAKES = {
    "local_micro":    dict(label="Local micro-quake (M2-3, ~15 km)", sp=(1.2, 2.5), fc=(6, 16), dur=(2.5, 5), amp=(10, 40), rise=.08, s_ratio=2.5, desc="Small, sharp, high-frequency, short coda."),
    "local_moderate": dict(label="Local moderate (M4-5, ~60 km)", sp=(5, 9), fc=(3, 10), dur=(7, 12), amp=(40, 150), rise=.15, s_ratio=2.8, desc="Clear P then stronger S, medium coda."),
    "regional":       dict(label="Regional (M5, ~120 km)", sp=(10, 14), fc=(2, 7), dur=(8, 14), amp=(25, 90), rise=.3, s_ratio=2.5, desc="Weaker P, late S, lower frequency."),
    "hindu_kush":     dict(label="Hindu Kush deep (M5.5, ~200 km depth)", sp=(8, 12), fc=(3, 12), dur=(5, 9), amp=(40, 140), rise=.1, s_ratio=3.0, desc="Intermediate-depth: impulsive P and S, short coda."),
    "strong_near":    dict(label="Strong near-field (M6+, ~25 km)", sp=(2, 4), fc=(1.5, 7), dur=(14, 20), amp=(250, 900), rise=.2, s_ratio=3.5, desc="Very large amplitude, long shaking."),
    "teleseismic":    dict(label="Distant great quake (M7+, 5000+ km)", sp=None, fc=(1, 3), dur=(10, 16), amp=(8, 25), rise=1.8, s_ratio=1, desc="Emergent low-frequency arrival, hard to detect fast."),
    "swarm":          dict(label="Micro-quake swarm (3 events)", sp=(1.2, 2.2), fc=(6, 15), dur=(2, 3.5), amp=(12, 40), rise=.08, s_ratio=2.5, desc="Several small events within seconds."),
    "doublet":        dict(label="Doublet (two M4 events 5 s apart)", sp=(4, 7), fc=(3, 9), dur=(5, 8), amp=(40, 120), rise=.15, s_ratio=2.8, desc="Second event arrives while first coda is still ringing."),
}


def _one(rng, q, tp, amp):
    sp = rng.uniform(*q["sp"]) if q["sp"] else None
    dur = rng.uniform(*q["dur"]); f1, f2 = q["fc"]; f1 *= rng.uniform(.8, 1.2); f2 *= rng.uniform(.8, 1.2)
    x = burst(tp, q["rise"], dur * .22) * band(rng, f1, f2) * (1.0 if sp else 1.0)
    ts = None
    if sp:
        ts = tp + sp
        x = x + q["s_ratio"] * burst(ts, q["rise"] * 2, dur * .35) * band(rng, f1 * .6, f2 * .7)
    x = x + .8 * burst(ts if ts else tp, 1.0, dur) * band(rng, f1 * .5, f2 * .6)   # coda
    return x / (np.abs(x).max() + 1e-12) * amp, ts


def make_quake(kind, rng, onset=5.0, strength=1.0):
    """Returns (x, p_time_s, s_time_s_or_None). x peak = type amplitude * strength (ambient units)."""
    q = QUAKES[kind]; amp = np.exp(rng.uniform(np.log(q["amp"][0]), np.log(q["amp"][1]))) * strength
    if kind == "swarm":
        x = np.zeros(N); ts = None
        for k, off in enumerate([0, rng.uniform(2, 4), rng.uniform(5, 8)]):
            if onset + off < 18: xe, ts_k = _one(rng, q, onset + off, amp * (1 if k == 0 else rng.uniform(.5, 1))); x += xe; ts = ts or ts_k
        return x, onset, ts
    if kind == "doublet":
        x1, ts = _one(rng, q, onset, amp); x2, _ = _one(rng, q, onset + 5, amp * rng.uniform(.8, 1.3)); return x1 + x2, onset, ts
    x, ts = _one(rng, q, onset, amp); return x, onset, ts


# --------------------------------------------------------------------------- NOISE SOURCES (each returns unit-RMS signal)
def _unit(x): return x / (x.std() + 1e-12)


def n_ambient(rng): return _unit(band(rng, .5, 18))


def n_traffic(rng):
    x = np.zeros(N)
    for _ in range(rng.randint(2, 6)):
        c, w = rng.uniform(1, 19), rng.uniform(1.2, 3.0)
        x += gauss(c, w) * (band(rng, 8, 25) * .7 + band(rng, 3, 8) * .6) * rng.uniform(.5, 1.2)
    return _unit(x)


def n_drilling(rng):
    rate = rng.uniform(12, 30); f0 = rng.uniform(12, 25); imp = np.zeros(N); t = rng.uniform(0, .1)
    while t < 20: imp[int(t * FS) % N] += rng.uniform(.7, 1.3); t += (1 / rate) * rng.uniform(.9, 1.1)
    k = np.arange(0, 60) / FS; ring = np.sin(2 * np.pi * f0 * k) * np.exp(-k / .05)
    on = np.zeros(N)
    for _ in range(rng.randint(2, 4)): c = rng.uniform(2, 18); on += (np.abs(T - c) < rng.uniform(1.5, 4))
    return _unit(np.convolve(imp, ring)[:N] * np.clip(on, 0, 1) + .05 * band(rng, 5, 30))


def n_machinery(rng):
    f0 = rng.uniform(6, 14); ph = rng.uniform(0, 6.28, 3); drift = 1 + .01 * np.cumsum(rng.standard_normal(N)) / 10
    x = sum(a * np.sin(2 * np.pi * f0 * (h + 1) * T * drift + ph[h]) for h, a in enumerate([1, .6, .35]) if f0 * (h + 1) < 45)
    return _unit(x * (1 + .1 * band(rng, .5, 2)) + .25 * band(rng, 10, 30))


def n_footsteps(rng):
    rate = rng.uniform(1.6, 2.2); x = np.zeros(N); t = rng.uniform(0, .5); k = np.arange(0, 40) / FS
    ring = np.sin(2 * np.pi * rng.uniform(8, 16) * k) * np.exp(-k / .08)
    while t < 20: x[int(t * FS) % N] += rng.uniform(.5, 1.5); t += 1 / rate * rng.uniform(.85, 1.15)
    env = gauss(rng.uniform(6, 14), rng.uniform(3, 6))
    return _unit(np.convolve(x, ring)[:N] * env + .03 * band(rng, 5, 20))


def n_train(rng):
    c = rng.uniform(7, 13); env = gauss(c, rng.uniform(3.5, 5.5))
    clicks = (np.sin(2 * np.pi * rng.uniform(3, 6) * T) > .97) * 1.0
    return _unit(env * (band(rng, 4, 18) + 1.2 * np.convolve(clicks, np.exp(-np.arange(0, 20) / 6.), "same")))


def n_wind(rng): return _unit(band(rng, .3, 4) * (.4 + np.sin(2 * np.pi * rng.uniform(.08, .25) * T + rng.uniform(0, 6)) ** 2))


def n_rain(rng):
    x = (rng.random(N) < .6).astype(float) * rng.exponential(1, N); k = np.arange(0, 30) / FS
    return _unit(np.convolve(x, np.sin(2 * np.pi * 15 * k) * np.exp(-k / .03))[:N])


def n_blast(rng):
    c = rng.uniform(4, 15); return _unit(burst(c, .03, rng.uniform(.5, 1.3)) * band(rng, 8, 25) + .35 * burst(c + rng.uniform(1.5, 3), .2, 1.2) * band(rng, 3, 10))


def n_aircraft(rng):
    c, w = rng.uniform(6, 14), rng.uniform(3, 5); f = 12 + 5 * np.tanh((T - c) / 4)
    return _unit(gauss(c, w) * (np.sin(2 * np.pi * np.cumsum(f) / FS) + .3 * band(rng, 8, 20)))


def n_electrical(rng):
    x = np.zeros(N)
    for _ in range(rng.randint(3, 8)): x[rng.randint(50, N - 50)] += rng.choice([-1, 1]) * rng.uniform(5, 15)
    for _ in range(rng.randint(0, 2)): x[rng.randint(100, N - 100):] += rng.choice([-1, 1]) * rng.uniform(.5, 2)
    return _unit(x + .02 * rng.standard_normal(N))


NOISES = {
    "traffic":    dict(label="Road traffic (trucks, buses, rickshaws)", icon="🚚", fn=n_traffic, desc="Repeated passes, 3-25 Hz, 1-3 s bursts."),
    "drilling":   dict(label="Drilling / jackhammer / construction", icon="🛠️", fn=n_drilling, desc="Periodic impacts with 12-25 Hz ringing."),
    "machinery":  dict(label="Machinery / generator / tube-well pump", icon="⚙️", fn=n_machinery, desc="Steady tone plus harmonics."),
    "footsteps":  dict(label="Footsteps / people walking", icon="🚶", fn=n_footsteps, desc="~2 impulses per second."),
    "train":      dict(label="Passing train", icon="🚆", fn=n_train, desc="Long rumble with wheel clicks."),
    "wind":       dict(label="Wind gusts", icon="💨", fn=n_wind, desc="Low-frequency gusting noise."),
    "rain":       dict(label="Rain / hail", icon="🌧️", fn=n_rain, desc="Dense small random impacts."),
    "aircraft":   dict(label="Aircraft / helicopter fly-over", icon="🚁", fn=n_aircraft, desc="Sweeping tone, 10-18 Hz."),
    "electrical": dict(label="Electrical spikes / sensor glitches", icon="⚡", fn=n_electrical, desc="Sparse large spikes and steps."),
    "blast":      dict(label="Quarry / construction blast (hard case)", icon="💥", fn=n_blast, desc="Impulsive, earthquake-like but NOT an earthquake."),
}


def make_noise(sources, rng, noise_db=10.0, sigma=1.0):
    """Ambient (always, sigma) + each chosen source at `noise_db` dB above ambient. Returns (total, added_only)."""
    amb = n_ambient(rng) * sigma; add = np.zeros(N)
    for s in sources: add = add + NOISES[s]["fn"](rng) * sigma * 10 ** (noise_db / 20)
    return amb + add, add


def simulate(kind, sources, rng, onset=5.0, strength=1.0, noise_db=10.0):
    """kind: quake key or None (noise only). Returns dict(x, p_time, s_time, truth, snr_db)."""
    noise, add = make_noise(sources, rng, noise_db)
    if kind is None: return dict(x=noise, p_time=None, s_time=None, truth=0, snr_db=None)
    q, p, s = make_quake(kind, rng, onset, strength)
    x = noise + q; i = int(p * FS)
    snr = 20 * np.log10((np.sqrt((q[i:i + 1000] ** 2).mean()) + 1e-9) / (np.sqrt((noise[i:i + 1000] ** 2).mean()) + 1e-9))
    return dict(x=x, p_time=p, s_time=s, truth=1, snr_db=float(snr))
