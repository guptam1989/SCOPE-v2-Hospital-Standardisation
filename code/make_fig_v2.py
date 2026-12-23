"""Fig. conf_v2: AUC vs confounding strength, ERM / ungated standardisation / SCOPE-v2, 95% t-CI over triples."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as st
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
D = [("Chest CT", "results/auto_ct_conf.csv"), ("Histopathology", "results/auto_cam_conf.csv"), ("Dermoscopy", "results/auto_isic_conf.csv"), ("Fundus", "results/auto_fundus_conf.csv")]
M = [("erm_ens", "ERM", "#257DE0", "o"), ("srcnorm_ens", "Ungated standardisation", "#F47230", "s"), ("scope2", "SCOPE-v2", "#00B894", "^")]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.1), sharey=False)
for a, (name, fn) in zip(ax, D):
    d = pd.read_csv(fn)
    sc = d[((d.method == "srcnorm_ens") & (d.rho < 1)) | ((d.method == "erm_ens") & (d.rho == 1))].copy(); sc["method"] = "scope2"
    d = pd.concat([d, sc]).groupby(["method", "rho", "A", "B", "C"]).auc.mean().reset_index()
    for k, lab, col, mk in M:
        g = d[d.method == k].groupby("rho").auc
        m, s, n = g.mean(), g.std(), g.count()
        h = s * st.t.ppf(0.975, n - 1) / np.sqrt(n)
        off = {"erm_ens": -0.006, "srcnorm_ens": 0.0, "scope2": 0.006}[k]
        a.errorbar(m.index + off, m.values, yerr=h.values, color=col, marker=mk, ms=4, lw=1.5, capsize=2, label=lab)
    a.set_title(name); a.set_xlabel(r"confounding strength $\rho$"); a.set_xticks([0.5, 0.7, 0.9]); a.set_xlim(0.45, 1.04)
    a.axhline(0.5, color="#999999", lw=0.8, ls="--"); a.grid(axis="y", color="#e5e5e5", lw=0.6)
ax[0].set_ylabel("AUC at held-out hospital")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, loc="upper center", ncol=3, fontsize=7)
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("figures/fig_conf_v2.pdf"); fig.savefig("figures/fig_conf_v2.png", dpi=150); print("saved")
