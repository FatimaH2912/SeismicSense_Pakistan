# SeismicSense Pakistan
### Noise-Robust AI-Based Earthquake Detection System

**Course:** CS-272 – Artificial Intelligence  
**Instructor:** Dr. Sohail Iqbal  
**Team Members:** Fatima Haroon-577112 and Noor Fatima-559891
**Institution:** National University of Sciences and Technology (NUST)  

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/AI-PyTorch-red)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-green)](https://fastapi.tiangolo.com/)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)]()

---

## 1. Project Overview

SeismicSense Pakistan is an AI-powered earthquake detection research prototype designed to distinguish genuine earthquake signals from environmental noise.

Earthquake monitoring systems frequently face interference from everyday activities such as road traffic, construction, drilling, machinery, trains, and other sources of ground vibration.

Traditional detection methods may mistake these vibrations for earthquake activity, resulting in false alarms or missed events.

Our project addresses this problem by implementing and comparing two earthquake detection approaches:

1. **STA/LTA:** A traditional signal-processing-based earthquake detection method.
2. **1D Convolutional Neural Network (1D-CNN):** An AI model trained to recognise earthquake patterns and distinguish them from background noise.

We also evaluate Random Forest and Support Vector Machine (SVM) classifiers to compare different machine learning approaches.

The application provides an interactive simulator, waveform visualisation, detector comparison, alert timing, benchmark results, historical earthquake catalogue, and waveform upload functionality.

**Important:** SeismicSense Pakistan is a detection research prototype. It does not predict earthquakes or provide an official earthquake warning service.

---

## 2. Problem Statement

Earthquake monitoring stations record ground vibrations continuously. However, not every vibration represents an earthquake.

Environmental activities can produce signals that resemble seismic events.

Examples include:

- Road traffic and heavy vehicles.
- Construction and drilling.
- Industrial machinery and generators.
- Passing trains.
- Wind and rainfall.
- Aircraft activity.
- Electrical spikes and sensor disturbances.
- Quarry and construction blasts.

A reliable detection system must identify earthquake-related patterns while avoiding unnecessary alerts.

### Our Objective

To develop and evaluate an AI-based earthquake detection system that:

- Identifies earthquake signals from seismic recordings.
- Distinguishes earthquake activity from environmental noise.
- Detects the earliest P-wave arrival.
- Measures detector response time.
- Reduces false alarms under noisy conditions.
- Compares AI performance against a traditional STA/LTA baseline.

### Target Users

- Seismic monitoring researchers.
- Earthquake data analysts.
- Geophysics students and researchers.
- Disaster-monitoring organisations.
- Developers of seismic monitoring systems.

---

## 3. AI Techniques and Related Approaches

### 3.1 STA/LTA – Traditional Baseline

STA/LTA stands for Short-Term Average / Long-Term Average.

It compares the energy of recent ground vibrations with the energy of the longer background signal.

Our implementation uses:

- Short-term window: 0.3 seconds.
- Long-term window: 3 seconds.
- Trigger threshold: 4.0.

When the ratio crosses the threshold, the system generates an alert.

**Advantages:**
- Computationally inexpensive.
- Fast response.
- Simple implementation.

**Limitations:**
- Sudden environmental vibrations can trigger false alarms.
- It does not learn earthquake patterns from training examples.

### 3.2 Random Forest

Random Forest is an ensemble machine learning algorithm that combines predictions from multiple decision trees.

It analyses extracted signal features and classifies them as earthquake-related or background activity.

### 3.3 Support Vector Machine (SVM)

SVM identifies a decision boundary that separates earthquake and noise examples in a feature space.

Our implementation uses an RBF kernel with feature standardisation.

### 3.4 One-Dimensional Convolutional Neural Network

Our primary AI approach is a 1D Convolutional Neural Network.

A CNN learns patterns directly from sequential signal data.

Unlike image classification, which studies pixels in two dimensions, a 1D CNN studies how signal amplitude changes over time.

Our network contains:

- Three convolutional blocks.
- Batch normalisation.
- ReLU activation.
- Max pooling.
- Global average and maximum pooling.
- A final classification layer.

The model produces a probability score representing how likely a signal window is to contain an earthquake.

**Why we selected a 1D CNN:**

Earthquake recordings are time-series signals. A 1D CNN can learn patterns such as changes in amplitude, frequency content, and waveform shape without requiring us to manually define every pattern.

---

## 4. Dataset and Data Sources

The project uses both real seismic recordings and computer-generated signals.

It is important to distinguish the research dataset from the interactive demonstration dataset.

### 4.1 Real Seismic Dataset

The processed research dataset contains:

| Category | Episodes |
|---|---:|
| Labelled earthquake events | 254 |
| Background/noise episodes | 488 |
| Total | 742 |

Each episode contains:

- 2,000 samples.
- 100 Hz sampling frequency.
- 20 seconds of waveform data.
- One vertical seismic component.

The dataset is constructed from the following sources:

**A. PhaseNet**

- 154 labelled earthquake records.
- P-wave arrival information.
- Real pre-event background noise.
- Source: AI4EPS PhaseNet repository.

**B. STEAD**

- 100 labelled earthquake records.
- Includes seismic metadata such as magnitude, distance, and arrival information.
- Source: EQTransformer repository's STEAD sample.

**C. Continuous seismic recordings**

- CI.CLC and CI.CCC seismic stations.
- Ridgecrest, California.
- Recorded on 4 July 2019.
- Real ambient noise used for evaluation and noise augmentation.

### 4.2 Dataset Composition

The 742 processed episodes consist of:

- 154 PhaseNet earthquake episodes.
- 100 STEAD earthquake episodes.
- 308 PhaseNet pre-event noise episodes.
- 180 continuous California noise episodes.

### 4.3 Synthetic Demonstration Dataset

The interactive demo also uses a separate dataset of 2,400 computer-generated episodes:

- 1,200 earthquake examples.
- 1,200 noise-only examples.

These signals are generated to represent different earthquake types and environmental noise conditions.

They are used for demonstration-model training and synthetic benchmark experiments.

**Synthetic data is not the same as real earthquake recordings.** The simulator uses stylised signals to demonstrate detector behaviour.

### 4.4 Data Sources and Licences

| Source | Purpose | Licence information |
|---|---|---|
| PhaseNet | Earthquake and pre-event noise records | MIT |
| STEAD / EQTransformer sample | Labelled earthquake records | MIT / CC0, according to the source repository |
| PhaseNet continuous records | Real ambient noise | MIT |
| Pakistan earthquake catalogue | Historical event map | CC BY-SA source attribution |

Source repositories:

- PhaseNet: https://github.com/AI4EPS/PhaseNet
- EQTransformer: https://github.com/smousavi05/EQTransformer

The Pakistan historical earthquake catalogue is used for geographical context and is separate from the waveform dataset used in the detector experiments.

Detailed source documentation is available in `data/DATA_SOURCES.md`.

### 4.5 Important Geographic Limitation

Although the project focuses on Pakistan, the real waveform experiments currently use California recordings.

Suitable Pakistani station waveforms were not available during the dataset preparation process.

A separate optional download script is provided for attempting to retrieve waveforms from station II.NIL in Islamabad. It has not been validated as a completed Pakistani dataset pipeline.

---

## 5. Data Preprocessing

Before training and detection, the seismic signals undergo preprocessing.

### Step 1: Signal Preparation

The recordings are represented as 20-second vertical-component waveforms sampled at 100 Hz.

### Step 2: Demeaning

The average of the initial three seconds is subtracted from the waveform to remove its baseline offset.

### Step 3: Band-Pass Filtering

A fourth-order Butterworth band-pass filter is applied between 1 Hz and 20 Hz.

This reduces unwanted frequency components outside the selected range.

### Step 4: Background Noise Estimation

The background noise level is estimated using the signal's RMS-related standard deviation over the interval from 1.0 to 3.5 seconds.

### Step 5: Window Generation

The waveform is divided into overlapping windows:

- Window duration: 3 seconds.
- Window movement: 0.5 seconds.
- Each window is normalised using the estimated background level.

### Step 6: Classification

The trained model evaluates each window and produces an earthquake probability.

A window with a probability of at least 0.5 is considered positive.

Two consecutive positive windows are required to trigger an AI alert.

This persistence requirement helps avoid reacting to a single unusual window.

---

## 6. System Architecture

The application consists of three main layers.

### Frontend

Developed using:

- HTML.
- CSS.
- JavaScript.
- HTML Canvas for waveform and chart rendering.

The frontend provides the simulator, detector comparison, graphs, benchmark, historical catalogue, and waveform upload interface.

### Backend

Developed using:

- Python.
- FastAPI.
- NumPy.
- SciPy.
- Pandas.
- PyTorch.
- Scikit-learn.
- SQLAlchemy.

The backend handles signal generation, preprocessing, AI inference, traditional detection, benchmarking, and database operations.

### Database

SQLite is used by default through SQLAlchemy.

It stores:

- Historical earthquake catalogue records.
- Simulation run history.
- Selected noise conditions.
- Detector outcomes.
- Detection latency.
- Other run-related measurements.

The database is created automatically when the application starts.

---

## 7. Detection Workflow

The overall detection pipeline is:

1. Receive a seismic waveform.
2. Generate or load the signal.
3. Remove the initial baseline offset.
4. Apply the band-pass filter.
5. Estimate background noise.
6. Create overlapping three-second windows.
7. Send the windows to the 1D CNN.
8. Calculate earthquake probabilities.
9. Check the probability threshold.
10. Require two consecutive positive windows.
11. Generate an alert.
12. Compare the AI alert with the STA/LTA result.
13. Calculate detection status and latency.
14. Store the run in the database.

The STA/LTA detector independently processes the filtered signal using its short-term and long-term energy ratio.

---

## 8. Application Features

### 8.1 Live Earthquake Simulator

The user can select different earthquake scenarios, adjust earthquake strength, and control environmental noise.

### 8.2 Multiple Earthquake Scenarios

The simulator supports:

- Local micro-earthquakes.
- Local moderate earthquakes.
- Regional earthquakes.
- Hindu Kush deep earthquakes.
- Strong near-field earthquakes.
- Distant large earthquakes.
- Earthquake swarms.
- Double earthquake events.

### 8.3 Ten Environmental Noise Sources

The application can simulate:

1. Road traffic.
2. Drilling and construction.
3. Machinery and generators.
4. Footsteps.
5. Passing trains.
6. Wind.
7. Rain.
8. Aircraft.
9. Electrical disturbances.
10. Quarry and construction blasts.

### 8.4 Detector Comparison

The system compares:

- AI 1D-CNN.
- Traditional STA/LTA.

Both detector outcomes are displayed simultaneously.

### 8.5 Alert Timing

The application measures the time between the known P-wave onset and the detector's first qualifying alert.

This makes it possible to compare detection speed.

### 8.6 Waveform Visualisation

The application includes:

- Seismogram waveform.
- STA/LTA ratio graph.
- AI earthquake probability graph.
- P-wave and S-wave markers.
- Detector alert markers.

### 8.7 Benchmark Dashboard

The benchmark displays performance across noise conditions and detector types.

### 8.8 Historical Pakistan Earthquake Catalogue

A map presents historical earthquake events in Pakistan using approximate geographical coordinates.

### 8.9 Waveform Upload

Users can upload their own CSV or TXT waveform.

Expected format:

- One amplitude column.
- Sampling frequency: 100 Hz.
- Ideally 2,000 samples.
- First 3.5 seconds should contain background activity.

At least 600 samples are required by the API.

### 8.10 Run History

Simulation results are stored in the SQLite database and can be reviewed in the application.

---

## 9. Experimental Setup and Evaluation

We compare four detection approaches:

1. STA/LTA.
2. Random Forest.
3. SVM.
4. 1D CNN.

### Evaluation Method

The main research experiments use five-fold group-aware cross-validation.

This means the data is divided into five groups for evaluation.

Records belonging to the same original event or continuous-noise block are kept within the same fold, helping prevent data leakage between training and testing.

We evaluate two training conditions:

**Clean Training**

Models are trained using the original training episodes.

**Noise-Augmented Training**

Models are trained using clean, low, medium, and high noise conditions.

The test episodes are evaluated at all four noise levels.

### Noise Conditions

| Level | SNR |
|---|---:|
| Clean | Original signal |
| Low | 10 dB |
| Medium | 0 dB |
| High | -10 dB |

SNR means Signal-to-Noise Ratio. It describes the strength of the earthquake signal relative to the added noise.

### Evaluation Metrics

**Precision:** How many generated earthquake alerts were correct.

**Recall:** How many actual earthquake events were successfully detected.

**F1 Score:** A combined measurement of precision and recall.

**False Alarm Rate:** How frequently noise-only episodes incorrectly trigger alerts.

**Missed Event Rate:** The proportion of actual earthquakes not detected.

**Detection Latency:** The time between the known P-wave onset and the qualifying detector alert.

---

## 10. Experimental Results

The following values are mean F1 scores across five evaluation folds, taken from `results/metrics_summary.csv`.

### Noise-Augmented Training Results

| Model | Clean | Low | Medium | High |
|---|---:|---:|---:|---:|
| STA/LTA | 0.703 | 0.594 | 0.448 | 0.337 |
| Random Forest | 0.749 | 0.684 | 0.585 | **0.460** |
| SVM | 0.709 | 0.609 | 0.538 | 0.433 |
| 1D CNN | 0.770 | 0.651 | 0.571 | 0.422 |

### Clean-Training Results

| Model | Clean | Low | Medium | High |
|---|---:|---:|---:|---:|
| STA/LTA | 0.743 | 0.583 | 0.394 | 0.319 |
| Random Forest | 0.824 | 0.670 | 0.441 | 0.336 |
| SVM | 0.800 | 0.639 | 0.480 | 0.341 |
| 1D CNN | 0.819 | 0.679 | 0.446 | 0.320 |

### Key Findings

1. All detection approaches experience a decline in performance as noise increases.
2. Noise augmentation improves the 1D CNN's high-noise F1 score from 0.320 to 0.422.
3. Under high noise with augmented training, the 1D CNN achieves 0.422 compared with 0.337 for STA/LTA.
4. Random Forest achieves the highest high-noise F1 score in this experiment, at 0.460.
5. STA/LTA generally responds faster than the window-based machine learning models.
6. Noise augmentation improves robustness but can reduce performance under clean conditions.

These results show that AI-based approaches can improve detection under noisy conditions, although no single model performs best in every situation.

Full results are available in:

- `results/RESULTS.md`
- `results/metrics_summary.csv`
- `results/metrics_per_fold.csv`
- `results/f1_model_x_noise.csv`

**Note:** The live simulator also contains a separate synthetic held-out benchmark in `models/demo_eval.json`. Those demo benchmark results must not be confused with the five-fold real-data research results above.

---

## 11. Limitations

The project has several limitations:

1. Pakistani seismic waveforms were not available for the completed real-data experiments.
2. Real-data evaluation uses California seismic recordings.
3. Synthetic earthquake signals are stylised examples, not complete physical earthquake simulations.
4. Quarry blasts and some other sudden disturbances can still produce false alarms.
5. Detection latency depends on the signal, noise level, and detector design.
6. Noise-only recordings may contain unlabelled small seismic events.
7. The current prototype is not a certified early-warning system.
8. The system detects earthquake activity; it does not predict future earthquakes.

These limitations are important when interpreting the results.

---

## 12. Future Improvements

Possible future developments include:

- Fine-tuning and evaluating the model using actual Pakistani seismic station recordings.
- Collecting more labelled earthquake and noise samples.
- Improving discrimination between earthquakes and quarry blasts.
- Testing additional deep learning architectures.
- Optimising model inference latency.
- Expanding the geographical earthquake catalogue.
- Supporting additional seismic stations and waveform formats.
- Developing a multi-station detection architecture.
- Improving model explainability and reliability.
- Evaluating the system in collaboration with seismic monitoring organisations.

---

## 13. Installation and Execution

### Requirements

- Python 3.10 or later.
- pip.
- Internet access for installing packages.
- Recommended: 8 GB RAM or more.

### Step 1: Clone the Repository

```bash
git clone https://github.com/FatimaH2912/SeismicSense_Pakistan.git
```

### Step 2: Open the Project Folder

```bash
cd SeismicSense_Pakistan
```

### Step 3: Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4: Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Start the Application

```bash
python run.py
```

The application starts locally at:

http://127.0.0.1:8000

The browser opens automatically.

Press `Ctrl + C` in the terminal to stop the application.

### Retrain the Demonstration Model

```bash
python run.py --retrain
```

This rebuilds the synthetic demonstration training data and retrains the demonstration CNN.

**Important:** Retraining is not required for a normal demonstration when the supplied trained model is present.

---

## 14. API Endpoints

The FastAPI backend exposes the following endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Open the application |
| `/api/health` | GET | Check backend status |
| `/api/catalog` | GET | Get earthquake, noise and preset options |
| `/api/simulate` | POST | Generate and analyse a simulation |
| `/api/analyze` | POST | Analyse an uploaded waveform |
| `/api/benchmark` | GET | Retrieve benchmark results |
| `/api/earthquakes` | GET | Retrieve historical catalogue |
| `/api/runs` | GET | Retrieve recent simulation runs |

API documentation is available locally at:

http://127.0.0.1:8000/docs

---

## 15. Project Structure

```text
SeismicSense_Pakistan/
│
├── backend/
│   ├── main.py
│   ├── detector.py
│   ├── synth.py
│   └── train_demo.py
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── data/
│   ├── raw/
│   ├── processed/
│   ├── demo/
│   ├── pakistan_catalog.csv
│   └── DATA_SOURCES.md
│
├── models/
│   ├── demo_cnn.pt
│   └── demo_eval.json
│
├── src/
│   └── seismicsense/
│       ├── config.py
│       ├── data.py
│       ├── detectors.py
│       ├── features.py
│       ├── metrics.py
│       ├── noise.py
│       ├── preprocess.py
│       ├── windows.py
│       └── experiment.py
│
├── scripts/
│   ├── 00_fetch_pakistan_waveforms.py
│   ├── 01_build_dataset.py
│   ├── 02_run_experiments.py
│   ├── 03_aggregate.py
│   └── 05_prepare_demo.py
│
├── results/
│   ├── raw/
│   ├── figures/
│   ├── metrics_summary.csv
│   ├── metrics_per_fold.csv
│   ├── f1_model_x_noise.csv
│   └── RESULTS.md
│
├── requirements.txt
├── run.py
└── README.md
```

## 16. References

1. PhaseNet repository: https://github.com/AI4EPS/PhaseNet

2. EQTransformer repository: https://github.com/smousavi05/EQTransformer

3. PyTorch documentation: https://pytorch.org/docs/

4. FastAPI documentation: https://fastapi.tiangolo.com/

5. SciPy documentation: https://docs.scipy.org/doc/scipy/

6. Scikit-learn documentation: https://scikit-learn.org/

7. Historical Pakistan earthquake catalogue: https://en.wikipedia.org/wiki/List_of_earthquakes_in_Pakistan

---

## 18. Academic Integrity and Acknowledgements

SeismicSense Pakistan uses existing open-source libraries and publicly available seismic datasets.

The external datasets and research publications are acknowledged in this repository.

Third-party datasets and resources remain subject to their respective licences.

---

## 19. GitHub Link
**Repository:** https://github.com/FatimaH2912/SeismicSense_Pakistan

**Final Statement:**

SeismicSense Pakistan demonstrates how artificial intelligence and signal processing can be combined to distinguish earthquake activity from environmental noise. Through traditional baseline comparison, machine learning experiments, and an interactive demonstration, the project explores the potential of noise-robust earthquake detection.