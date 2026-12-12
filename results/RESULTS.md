# Results – F1, mean over 5 folds (filled by scripts/03_aggregate.py; see metrics_summary.csv for all metrics ± sd)
| Training | Model | Clean | Low | Medium | High |
|---|---|---|---|---|---|
| clean | STA/LTA | 0.743 | 0.583 | 0.394 | 0.319 |
| clean | Random Forest | 0.824 | 0.670 | 0.441 | 0.336 |
| clean | SVM | 0.800 | 0.639 | 0.480 | 0.341 |
| clean | 1D CNN | 0.819 | 0.679 | 0.446 | 0.320 |
| aug | STA/LTA | 0.703 | 0.594 | 0.448 | 0.337 |
| aug | Random Forest | 0.749 | 0.684 | 0.585 | 0.460 |
| aug | SVM | 0.709 | 0.609 | 0.538 | 0.433 |
| aug | 1D CNN | 0.770 | 0.651 | 0.571 | 0.422 |

Findings (for the 4 hypotheses): (1) ML beats STA/LTA in most cells (not all: e.g. High noise, clean-trained, differences ≤0.02). (2) All detectors degrade as noise rises (F1 roughly halves Clean→High). (3) Noise-augmented training lifts Medium/High F1 by about 0.06–0.14 for RF/SVM/CNN but costs ~0.05–0.1 on Clean and raises false alarms. (4) STA/LTA is far faster (median latency 0.1–0.2 s vs 0.4–1.75 s for window-based ML, which is limited by the 3 s window/2-window persistence). Differences between RF, SVM and CNN are small relative to fold variance – no ranking is claimed.
