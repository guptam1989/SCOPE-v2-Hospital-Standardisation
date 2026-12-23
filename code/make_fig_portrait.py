"""Single-column portrait figures (3.5 in wide, at most 3.9 in tall) for the IEEE Access layout.
fig_protocol_gap.pdf : IDA vs ResNet-50 under slice / patient / held-out-hospital splits (panels stacked)
fig_conf_rev.pdf     : AUC vs confounding strength, one panel per collection (balanced accuracy is in Table rev_conf)
fig_sens_rev.pdf     : (a) AUC change vs number of unlabelled cases, (b) balanced accuracy vs batch prevalence
Reads only result files (results/cnn_shortcut_s*.csv, results/rev_<kind>_conf.csv, results/rev_<kind>_sens.csv)."""
import glob, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as st

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#8e44ad", "#c0392b"]
plt.rcParams.update({"font.family": "serif", "font.size": 7, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlesize": 7.5, "legend.fontsize": 6.5})
W = 3.5
os.makedirs("figures", exist_ok=True)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)


# ---------------- protocol gap (two panels stacked)
fs = glob.glob("results/cnn_shortcut_s*.csv")
if fs:
    d = pd.concat(pd.read_csv(f) for f in fs)
    order = ["slice", "patient", "loso_Rahimzadeh", "loso_SPGC", "loso_Morozov"]
    names = ["Random\nslices", "Patient\nsplit", "Held-out\nCOVID-CTset", "Held-out\nSPGC", "Held-out\nMosMedData"]
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.6), sharex=True)
    for ax, (met, lab) in zip(axes, [("slice_acc", "Slice accuracy"), ("patient_auc", "Patient-level AUC")]):
        x = np.arange(len(order)); w = 0.38
        for j, (m, mn, h) in enumerate([("ida", "IDA (SE-ResNet50 + attention)", ""), ("resnet50", "ResNet-50", "////")]):
            g = d[d.model == m].groupby("protocol")[met].agg(["mean", "std"]).loc[order]
            ax.bar(x + (j - .5) * w, g["mean"], w - 0.03, yerr=g["std"], color=CAT[j], hatch=h, edgecolor="white", lw=0,
                   error_kw=dict(ecolor=INK, lw=0.6, capsize=1.5), label=mn)
        ax.set_ylim(0, 1.05); ax.set_ylabel(lab); style(ax); ax.axvline(1.5, color=AXIS, lw=0.6, ls="--")
    axes[1].set_xticks(np.arange(len(order)), names, fontsize=6.3)
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, loc="upper center", ncol=2, labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("figures/fig_protocol_gap.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- confounding: AUC only, one panel per collection
D = [("Chest CT", "ct"), ("Histopathology", "camelyon"), ("Dermoscopy", "isic"), ("Fundus (DR)", "fundus"),
     ("Glaucoma", "smdg"), ("Chest X-ray", "cxr")]
D = [(n, k) for n, k in D if os.path.exists(f"results/rev_{k}_conf.csv")]
M = [("erm_rev", "ERM", CAT[0], "o", -0.008), ("srcnorm_rev_ungated", "Ungated std.", CAT[1], "s", 0.0),
     ("scope_rev", "SCOPE (proposed)", CAT[2], "^", 0.008)]
if D:
    nr = int(np.ceil(len(D) / 2))
    fig, ax = plt.subplots(nr, 2, figsize=(W, min(3.9, 1.25 * nr + 0.35)), squeeze=False, sharex=True)
    for j, (name, k) in enumerate(D):
        a = ax[j // 2, j % 2]
        d = pd.read_csv(f"results/rev_{k}_conf.csv").groupby(["method", "rho", "A", "B", "C"])["auc"].mean().reset_index()
        for key, lab, col, mk, off in M:
            g = d[d.method == key].groupby("rho")["auc"]
            m, s, n = g.mean(), g.std(), g.count()
            h = (s * st.t.ppf(0.975, np.maximum(n - 1, 1)) / np.sqrt(n)).fillna(0)
            a.errorbar(m.index + off, m.values, yerr=h.values, color=col, marker=mk, ms=2.8, lw=1.1, capsize=1.5, label=lab)
        a.set_xticks([0.5, 0.7, 0.9, 1.0]); a.set_xlim(0.45, 1.04)
        a.axhline(0.5, color="#999999", lw=0.7, ls="--"); style(a); a.set_title(name, pad=2)
        if j % 2 == 0:
            a.set_ylabel("AUC")
    for j in range(len(D), nr * 2):
        ax[j // 2, j % 2].axis("off")
    for a in ax[-1]:
        a.set_xlabel(r"confounding $\rho$")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6); fig.savefig("figures/fig_conf_rev.pdf"); plt.close(fig)

# ---------------- sensitivity: (a) n_t, (b) balanced accuracy vs prevalence
fig, ax = plt.subplots(2, 1, figsize=(W, 3.6))
for i, (name, k) in enumerate(D):
    f = f"results/rev_{k}_sens.csv"
    if not os.path.exists(f):
        continue
    d = pd.read_csv(f); col = CAT[[x for _, x in [("", "ct"), ("", "camelyon"), ("", "isic"), ("", "fundus"), ("", "smdg"), ("", "cxr")]].index(k)]
    n = d[d.kind == "n_t"]; full = n.groupby("site").x.max()
    ref = n[n.x == n.site.map(full)][["site", "auc"]].rename(columns={"auc": "full"})
    rel = n[n.x < n.site.map(full)].merge(ref, on="site"); rel["drop"] = rel.auc - rel.full
    g = rel.groupby("x")["drop"].agg(["mean", "std"])
    ax[0].errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=2.5, lw=1.1, capsize=1.5, color=col, label=name)
    a_ = d[d.kind == "prev_scope"].groupby("x")["bacc"].mean(); e_ = d[d.kind == "prev_erm"].groupby("x")["bacc"].mean()
    if len(a_):
        ax[1].plot(a_.index, a_.values, marker="o", ms=2.5, lw=1.1, color=col)
        ax[1].plot(e_.index, e_.values, marker="s", ms=2.5, lw=0.9, ls="--", color=col, alpha=0.7)
ax[0].axhline(0, color="#999", lw=0.7); ax[0].set_xscale("log"); style(ax[0])
ax[0].set_xlabel("unlabelled cases used, $n_t$"); ax[0].set_ylabel("AUC change vs. all cases"); ax[0].set_title("(a)", loc="left", pad=2)
ax[1].set_xlabel(r"prevalence $\pi$ in the test batch"); ax[1].set_ylabel("balanced accuracy"); style(ax[1]); ax[1].set_title("(b)", loc="left", pad=2)
ax[0].legend(frameon=False, ncol=2, loc="lower right")
ax[1].legend([Line2D([], [], color="#444", lw=1.1, marker="o", ms=2.5), Line2D([], [], color="#444", lw=0.9, ls="--", marker="s", ms=2.5)],
             ["SCOPE", "ERM"], frameon=False, loc="lower center", ncol=2)
fig.tight_layout(h_pad=0.8); fig.savefig("figures/fig_sens_rev.pdf"); plt.close(fig)
print("saved portrait figures", [k for _, k in D])
