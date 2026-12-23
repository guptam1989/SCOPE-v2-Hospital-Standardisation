"""Mechanism analysis: how much hospital information each frozen encoder carries, before and after the
per-source standardisation of SCOPE (Phases 3-4). Hospital identity is predicted within each class with a
linear probe (5-fold stratified CV, balanced accuracy), so the score cannot come from the label itself.
Writes results/mechanism.csv, figures/fig_mechanism.pdf and macros into tables/numbers_mech.tex.
usage: mechanism.py   (run from ~/fragmm)"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from scope import load_feats, build

BS = chr(92)
DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))


def per_source_std(X, s):
    Z = np.empty_like(X)
    for v in np.unique(s):
        m = s == v
        Z[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-6)
    return Z


def source_bacc(X, y, s, min_n=20):
    """Mean over classes of the within-class balanced accuracy of predicting the source."""
    out, chance = [], []
    for c in np.unique(y):
        m = y == c
        vc = pd.Series(s[m]).value_counts()
        keep = vc[vc >= min_n].index
        if len(keep) < 2:
            continue
        mm = m & np.isin(s, keep)
        Xc = StandardScaler().fit_transform(X[mm])
        clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced")
        p = cross_val_predict(clf, Xc, s[mm], cv=StratifiedKFold(5, shuffle=True, random_state=0))
        out.append(balanced_accuracy_score(s[mm], p)); chance.append(1 / len(keep))
    return float(np.mean(out)), float(np.mean(chance))


rows = []
for kind, var, name in [("ct", "roi", "CT"), ("camelyon", "stain", "Histology")]:
    F, y, s, _ = load_feats(kind, var)
    for enc in sorted(F) + ["concat"]:
        X = build(F, enc).astype(np.float64)
        b0, ch = source_bacc(X, y, s)
        b1, _ = source_bacc(per_source_std(X, s), y, s)
        rows.append(dict(data=name, enc=enc, before=b0, after=b1, chance=ch))
        print(rows[-1], flush=True)
R = pd.DataFrame(rows)
R.to_csv("results/mechanism.csv", index=False)

with open("tables/numbers_mech.tex", "w") as f:
    for _, r in R.iterrows():
        tag = "".join(DIG.get(ch, ch) for ch in f"mech{r.data}{r.enc.capitalize()}" if ch.isalnum())
        f.write(f"{BS}newcommand{{{BS}{tag}Before}}{{{r.before:.3f}}}\n")
        f.write(f"{BS}newcommand{{{BS}{tag}After}}{{{r.after:.3f}}}\n")
    for d in R.data.unique():
        f.write(f"{BS}newcommand{{{BS}mech{d}Chance}}{{{R[R.data == d].chance.iloc[0]:.3f}}}\n")

CAT = ["#257de0", "#f47230"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
LAB = {"bclip": "BiomedCLIP", "dinov2": "DINOv2", "dom": "Domain", "concat": "All three"}
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.4), sharey=True)
for ax, d in zip(axes, ["CT", "Histology"]):
    t = R[R.data == d].set_index("enc").loc[["bclip", "dinov2", "dom", "concat"]]
    x = np.arange(len(t)); w = 0.36
    for k, (col, lab) in enumerate([("before", "Before standardisation"), ("after", "After per-hospital standardisation")]):
        bars = ax.bar(x + (k - 0.5) * (w + 0.02), t[col], w, color=CAT[k], label=lab, zorder=3)
        for b, v in zip(bars, t[col]):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK)
    ax.axhline(t.chance.iloc[0], color=INK2, lw=0.8, ls="--", zorder=2)
    ax.text(len(t) - 0.5, t.chance.iloc[0] + 0.02, "chance", ha="right", fontsize=6.5, color=INK2)
    ax.set_xticks(x); ax.set_xticklabels([LAB[e] for e in t.index]); ax.set_ylim(0, 1.05)
    ax.set_title("Chest CT (Phase 1 input)" if d == "CT" else "Histopathology (stain-normalised)", color=INK, fontsize=8)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("Hospital prediction within class\n(balanced accuracy)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=2, fontsize=7, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("figures/fig_mechanism.pdf", bbox_inches="tight")
print(R.round(3).to_string())
