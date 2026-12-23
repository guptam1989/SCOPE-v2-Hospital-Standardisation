"""Figures for the revised SCOPE layer: fig_conf_rev (AUC and balanced accuracy vs confounding) and fig_sens_rev."""
import os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats as st
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
D = [("Chest CT", "ct"), ("Histopathology", "camelyon"), ("Dermoscopy", "isic"), ("Fundus (DR)", "fundus"), ("Glaucoma", "smdg")]
D = [(n, k) for n, k in D if os.path.exists(f"results/rev_{k}_conf.csv")]
M = [("erm_rev", "ERM", "#257DE0", "o", -0.006), ("srcnorm_rev_ungated", "Ungated standardisation", "#F47230", "s", 0.0),
     ("scope_rev", "SCOPE (proposed)", "#00B894", "^", 0.006)]

fig, ax = plt.subplots(2, len(D), figsize=(7.2, 3.9), squeeze=False)
for j, (name, k) in enumerate(D):
    d = pd.read_csv(f"results/rev_{k}_conf.csv").groupby(["method", "rho", "A", "B", "C"])[["auc", "bacc"]].mean().reset_index()
    for i, met in enumerate(("auc", "bacc")):
        a = ax[i, j]
        for key, lab, col, mk, off in M:
            g = d[d.method == key].groupby("rho")[met]
            m, s, n = g.mean(), g.std(), g.count()
            h = s * st.t.ppf(0.975, n - 1) / np.sqrt(n)
            a.errorbar(m.index + off, m.values, yerr=h.values, color=col, marker=mk, ms=3.5, lw=1.4, capsize=2, label=lab)
        a.set_xticks([0.5, 0.7, 0.9]); a.set_xlim(0.45, 1.04)
        a.axhline(0.5, color="#999999", lw=0.8, ls="--"); a.grid(axis="y", color="#e5e5e5", lw=0.6)
        if i == 0:
            a.set_title(name)
        else:
            a.set_xlabel(r"confounding $\rho$")
ax[0, 0].set_ylabel("AUC"); ax[1, 0].set_ylabel("balanced accuracy")
h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="upper center", ncol=3, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("figures/fig_conf_rev.pdf"); fig.savefig("figures/fig_conf_rev.png", dpi=150)

# ---------------- sensitivity to the unlabelled batch
col = {"ct": "#257DE0", "camelyon": "#00B894", "isic": "#F47230", "fundus": "#8E44AD", "smdg": "#C0392B"}
fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.3))
for name, k in D:
    fs = f"results/rev_{k}_sens.csv"
    if not os.path.exists(fs):
        continue
    d = pd.read_csv(fs)
    n = d[d.kind == "n_t"]; full = n.groupby("site").x.max()
    ref = n[n.x == n.site.map(full)][["site", "auc"]].rename(columns={"auc": "full"})
    rel = n[n.x < n.site.map(full)].merge(ref, on="site"); rel["drop"] = rel.auc - rel.full
    g = rel.groupby("x")["drop"].agg(["mean", "std"])
    ax[0].errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=3, lw=1.4, capsize=2, color=col[k], label=name)
    for jj, met in enumerate(("auc", "bacc")):
        a_ = d[d.kind == "prev_scope"].groupby("x")[met].mean(); e_ = d[d.kind == "prev_erm"].groupby("x")[met].mean()
        if len(a_):
            ax[1 + jj].plot(a_.index, a_.values, marker="o", ms=3, lw=1.4, color=col[k])
            ax[1 + jj].plot(e_.index, e_.values, marker="s", ms=3, lw=1.1, ls="--", color=col[k], alpha=0.7)
ax[0].axhline(0, color="#999", lw=0.8); ax[0].set_xscale("log"); ax[0].set_xlabel("unlabelled cases used, $n_t$"); ax[0].set_ylabel("AUC change vs. all cases")
ax[1].set_xlabel("prevalence in the test batch"); ax[1].set_ylabel("AUC")
ax[2].set_xlabel("prevalence in the test batch"); ax[2].set_ylabel("balanced accuracy")
ax[0].legend(frameon=False, fontsize=6)
ax[2].legend([Line2D([], [], color="#444", lw=1.4, marker="o", ms=3), Line2D([], [], color="#444", lw=1.1, ls="--", marker="s", ms=3)],
             ["SCOPE", "ERM"], frameon=False, fontsize=6, loc="lower right")
fig.tight_layout(); fig.savefig("figures/fig_sens_rev.pdf"); fig.savefig("figures/fig_sens_rev.png", dpi=150)
print("saved", [k for _, k in D])
