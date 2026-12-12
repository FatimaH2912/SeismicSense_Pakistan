# SeismicSense Pakistan – noise-robust AI earthquake detection (research prototype)

## Start everything with ONE command
```
pip install -r requirements.txt
python run.py            # opens http://127.0.0.1:8000   (first start trains the demo AI if models/demo_cnn.pt is missing, ~2 min)
```
`python run.py --retrain` rebuilds the dummy dataset and retrains the model.

## Folder layout
```
run.py                 <- the one file you run
backend/               FastAPI API + database (main.py), detector/alert-timer (detector.py),
                       synthetic earthquake & noise generators (synth.py), demo training + benchmark (train_demo.py)
frontend/              index.html, style.css, app.js  (no external libraries - works offline)
models/                demo_cnn.pt (trained), demo_eval.json (benchmark)
data/demo/             DUMMY data: demo_train.npz (2400 synthetic episodes), demo_train_meta.csv, sample_waveforms/*.csv
data/raw/              REAL data: PhaseNet + STEAD sample earthquakes, CI.CLC/CCC continuous noise (see data/DATA_SOURCES.md)
data/pakistan_catalog.csv   real historical Pakistan events (Wikipedia list)
src/, scripts/, results/    research pipeline (STA/LTA, RF, SVM, CNN; 5-fold CV on real data)
DEMO_GUIDE.md          presentation script        TASK_DIVISION.md   who does what
```
## What the simulator does
Pick an earthquake type (8 synthetic types, a real recorded event, or none), any mix of 10 noise sources (traffic, drilling, generator, footsteps, train, wind, rain, aircraft, electrical spikes, quarry blast) and a noise strength. The signal plays back in real time; an **alert timer** runs from the P-wave onset and freezes when each detector (AI 1D-CNN vs classic STA/LTA) alerts. False alarms and misses are flagged, and compute time per window is shown. Runs are stored in the database (`/api/runs`); set `DATABASE_URL=postgresql+psycopg2://...` for PostgreSQL.

## Honest limits
Simulated signals are stylised stand-ins; benchmark numbers on them are demo numbers. Real-data evaluation (results/) uses California recordings because Pakistani waveforms were not downloadable when this was built (`scripts/00_fetch_pakistan_waveforms.py` is untested). Research prototype - not prediction, not an official warning system.
