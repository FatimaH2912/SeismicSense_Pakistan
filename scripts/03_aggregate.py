"""Step 3 - aggregate fold results into tables + figures. (Member B)"""
import sys, json, glob; sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from seismicsense.config import RES
rows = [r for f in sorted(glob.glob(str(RES / "raw/*.json"))) for r in json.load(open(f))["rows"]]
df = pd.DataFrame(rows); df.to_csv(RES / "metrics_per_fold.csv", index=False)
L = ["Clean", "Low", "Medium", "High"]; M = ["f1", "precision", "recall", "false_alarm_rate", "missed_rate", "latency_s"]
g = df.groupby(["model", "train_mode", "level"])[M].agg(["mean", "std"]); g.columns = ["_".join(c) for c in g.columns]
g = g.reset_index(); g["level"] = pd.Categorical(g.level, L); g = g.sort_values(["train_mode", "model", "level"]); g.to_csv(RES / "metrics_summary.csv", index=False)
pv = df.pivot_table(index=["train_mode", "model"], columns="level", values="f1", aggfunc="mean")[L].round(3); pv.to_csv(RES / "f1_model_x_noise.csv"); print(pv)
for m in ["false_alarm_rate", "missed_rate", "latency_s", "precision", "recall"]:
    print(m); print(df.pivot_table(index=["train_mode", "model"], columns="level", values=m, aggfunc="mean")[L].round(3))
col = {"STA/LTA": "#888", "Random Forest": "#2a9d8f", "SVM": "#e9c46a", "1D CNN": "#e76f51"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a, mode, t in zip(ax, ["clean", "aug"], ["Trained on clean data", "Trained with noise augmentation"]):
    for m, c in col.items():
        s = g[(g.model == m) & (g.train_mode == mode)]; a.errorbar(L, s.f1_mean, s.f1_std, marker="o", color=c, label=m, capsize=3)
    a.set_title(t); a.set_xlabel("Noise level"); a.grid(alpha=.3)
ax[0].set_ylabel("F1 (mean ± sd, 5 folds)"); ax[0].legend(); plt.tight_layout(); plt.savefig(RES / "figures/robustness_f1.png", dpi=130)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, m, t in zip(ax, ["false_alarm_rate", "latency_s"], ["False-alarm rate (noise episodes flagged)", "Median detection latency after P (s)"]):
    for k, c in col.items():
        s = g[(g.model == k) & (g.train_mode == "aug")]; a.plot(L, s[m + "_mean"], marker="o", color=c, label=k)
    a.set_title(t + " - aug-trained"); a.grid(alpha=.3)
ax[0].legend(); plt.tight_layout(); plt.savefig(RES / "figures/far_latency.png", dpi=130)
