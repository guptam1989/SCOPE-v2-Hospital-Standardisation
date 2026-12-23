"""Paper figures (vector PDF) generated only from result files.
fig_protocol_gap.pdf     : IDA vs ResNet-50 under slice / patient / held-out-source splits (3 seeds)
fig_confounding.pdf      : AUC vs confounding strength, 4 methods x 2 frozen encoders
fig_lab_transfer.pdf     : lab COVID-vs-control transfer AUC (train country x test country)
"""
import glob, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]          # reference palette slots 1-4, fixed order
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
os.makedirs("figures", exist_ok=True)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)


# ---------- Fig 1: protocol gap
d = pd.concat(pd.read_csv(f) for f in glob.glob("results/cnn_shortcut_s*.csv"))
order = ["slice", "patient", "loso_Rahimzadeh", "loso_SPGC", "loso_Morozov"]
names = ["Random\nslices", "Patient\nsplit", "Held-out\nCOVID-CTset", "Held-out\nSPGC", "Held-out\nMosMedData"]
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.6))
for ax, (met, lab) in zip(axes, [("slice_acc", "Slice accuracy"), ("patient_auc", "Patient-level AUC")]):
    x = np.arange(len(order)); w = 0.36
    for j, (m, mn, h) in enumerate([("ida", "IDA (SE-ResNet50 + attention)", ""), ("resnet50", "ResNet-50", "////")]):
        g = d[d.model == m].groupby("protocol")[met].agg(["mean", "std"]).loc[order]
        ax.bar(x + (j - .5) * w, g["mean"], w - 0.03, yerr=g["std"], color=CAT[j], hatch=h, edgecolor="white",
               lw=0, error_kw=dict(ecolor=INK, lw=0.7, capsize=2), label=mn)
        for xi, v, sd in zip(x, g["mean"], g["std"]):
            if met == "slice_acc":
                ax.text(xi + (j - .5) * w, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6, color=INK)
    ax.set_xticks(x, names, fontsize=6.5); ax.set_ylim(0, 1.1); ax.set_ylabel(lab); style(ax)
    ax.axvline(1.5, color=AXIS, lw=0.6, ls="--")
h_, l_ = axes[0].get_legend_handles_labels()
fig.legend(h_, l_, frameon=False, loc="upper center", ncol=2, fontsize=7, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig("figures/fig_protocol_gap.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 2: confounding curves
M = [("erm", "ERM", "o"), ("rw", "Re-weighting", "s"), ("erase", "Source erasure", "^"), ("wisce", "WISCE", "D")]
fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.3), sharey=True)
for ax, (enc, title) in zip(axes, [("dinov2", "DINOv2 features"), ("bclip", "BiomedCLIP features")]):
    c = pd.read_csv(f"results/final_deconf_{enc}_conf.csv")
    t = c.pivot_table(index="rho", columns="method", values="auc", aggfunc="mean")
    for k, (m, mn, mk) in enumerate(M):  # ERM on top and dashed, so it stays visible where re-weighting overlaps it
        top = m == "erm"
        ax.plot(t.index, t[m], color=CAT[k], lw=1.4 if top else 2, ls="--" if top else "-", marker=mk,
                ms=3.5 if top else 4, mec="white", mew=0.6, zorder=5 if top else 2, label=mn)
    ax.set_title(title, color=INK, fontsize=8); ax.set_xlabel(r"Confounding strength $\rho$"); style(ax)
axes[0].set_ylabel("AUC on unseen source"); axes[0].legend(frameon=False, fontsize=7, labelcolor=INK)
fig.tight_layout(); fig.savefig("figures/fig_confounding.pdf", bbox_inches="tight"); plt.close(fig)

# ---------- Fig 3: lab transfer heatmap
T = pd.read_csv("results/lab_transfer.csv", index_col=0)
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("seq", SEQ)
fig, ax = plt.subplots(figsize=(3.4, 2.7))
im = ax.imshow(T.values, cmap=cm, vmin=0.5, vmax=0.9)
for i in range(T.shape[0]):
    for j in range(T.shape[1]):
        v = T.values[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color="white" if v > 0.75 else INK,
                fontweight="bold" if i == j else "normal")
ax.set_xticks(range(T.shape[1]), T.columns); ax.set_yticks(range(T.shape[0]), T.index)
ax.set_xlabel("Test source"); ax.set_ylabel("Training source")
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.046); cb.outline.set_visible(False); cb.set_label("AUC", color=INK2)
fig.tight_layout(); fig.savefig("figures/fig_lab_transfer.pdf", bbox_inches="tight"); plt.close(fig)
print("figures written:", sorted(os.listdir("figures")))
