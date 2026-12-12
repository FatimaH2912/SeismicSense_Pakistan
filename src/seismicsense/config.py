"""Global constants shared by both team members. Change here, never hard-code elsewhere."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

FS = 100                      # Hz, all data are (re)sampled to 100 Hz
EP_LEN = 20 * FS              # episode length: 20 s
P_IDX = 4 * FS                # P-onset position inside every event episode (4 s)
WIN = 3 * FS                  # classifier window: 3 s (P-onset is at 4 s, so the first windows are pure pre-event background)
STRIDE = FS // 2              # window hop: 0.5 s
BAND = (1.0, 20.0)            # band-pass (Hz)
NOISE_EST = (FS, int(3.5 * FS))   # samples used for causal background-noise estimate (1.0-3.5 s)

# Controlled noise levels: SNR (dB) = RMS(event, P..P+10 s) / RMS(added real noise)
NOISE_LEVELS = {"Clean": None, "Low": 10.0, "Medium": 0.0, "High": -10.0}

# Detection-scoring rules (episode level)
EARLY_TOL = 0.5      # s: trigger earlier than P-0.5 s counts as a false alarm
LATE_LIMIT = 6.0     # s: trigger later than P+6 s counts as a missed event
POS_WIN_END = (1.0, 6.0)  # training label: window END between P+1 s and P+6 s -> "earthquake"
PERSIST = 2          # ML detectors need this many consecutive positive windows
N_FOLDS = 5
SEED = 42
