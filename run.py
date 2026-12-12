"""ONE FILE TO START THE WHOLE PROJECT:   python run.py
 - installs nothing; needs:  pip install -r requirements.txt
 - trains the demo AI on dummy data the first time (about 2 min) if models/demo_cnn.pt is missing  (force: python run.py --retrain)
 - starts backend + frontend on http://127.0.0.1:8000 and opens your browser"""
import sys, threading, time, webbrowser, subprocess, pathlib
ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend")); sys.path.insert(0, str(ROOT / "src"))
PORT = 8000
try:
    import fastapi, uvicorn, torch, scipy, sklearn, sqlalchemy, pandas  # noqa
except ImportError as e:
    sys.exit(f"Missing package: {e.name}.  Run:  pip install -r requirements.txt")
if "--retrain" in sys.argv or not (ROOT / "models" / "demo_cnn.pt").exists():
    print(">> Training demo model on dummy (synthetic) data + real episodes ..."); subprocess.check_call([sys.executable, str(ROOT / "backend" / "train_demo.py")])
if not (ROOT / "data" / "processed" / "episodes.npz").exists():
    print(">> Building real-episode dataset ..."); subprocess.check_call([sys.executable, str(ROOT / "scripts" / "01_build_dataset.py")], cwd=ROOT)
threading.Thread(target=lambda: (time.sleep(2.0), webbrowser.open(f"http://127.0.0.1:{PORT}")), daemon=True).start()
print(f">> SeismicSense running at http://127.0.0.1:{PORT}   (Ctrl+C to stop)")
import uvicorn
uvicorn.run("main:app", host="127.0.0.1", port=PORT, app_dir=str(ROOT / "backend"), log_level="warning")
