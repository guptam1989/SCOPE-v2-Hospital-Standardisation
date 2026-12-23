"""Macros and figure for the theory verification (Section 'Verification of the Additive Model').
Reads results/theory_simA.csv, theory_simB.csv, neff_<kind>.csv. Writes tables/numbers_th.tex (\\vt...),
results/neff_cells.csv, figures/fig_theory.pdf (single column, portrait, two panels)."""
import os, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
M = {}


def mac(k, v):
    M["vt" + "".join(W.get(c, c) for c in re.sub(r"[^A-Za-z0-9]", "", k))] = v


f3 = lambda x: f"{x:.3f}"
# ---------------- simulation A: population predictions
A = pd.read_csv("results/theory_simA.csv")
cA = A.groupby(["tau", "c"])[["erm", "pred_erm", "scope", "pred_scope"]].mean().reset_index()
mac("SimErmMae", f3((cA.erm - cA.pred_erm).abs().mean()))
mac("SimScopeMae", f3((cA.scope - cA.pred_scope).abs().mean()))
mac("SimOracle", f3(cA.pred_scope.iloc[0]))
r = cA[(cA.tau == 4) & (cA.c == 0.6)].iloc[0]
mac("SimErmWorst", f3(r.erm)); mac("SimErmWorstPred", f3(r.pred_erm)); mac("SimScopeWorst", f3(r.scope))
mac("SimScopeMin", f3(cA.scope.min()))
mac("SimCorr", f"{np.corrcoef(cA.erm, cA.pred_erm)[0, 1]:.2f}")


# ---------------- n_eff collapse (simulation B and real data)
def collapse(cells, key):
    """cells: rows with rho, cap, neff, auc. Reference = rho 0.5 curve in log n_eff; naive = rho 0.5 at same cap."""
    ref = cells[cells.rho == 0.5].sort_values("neff")
    lx, ly = np.log(ref.neff.values), ref.auc.values
    q = cells[(cells.rho > 0.5) & (cells.neff >= ref.neff.min()) & (cells.neff <= ref.neff.max())].copy()
    q["pred_neff"] = np.interp(np.log(q.neff), lx, ly)
    q["pred_naive"] = [ref.set_index(key).auc.get(k, np.nan) for k in q[key]]
    return q.dropna(subset=["pred_naive"])


Bd = pd.read_csv("results/theory_simB.csv")
cB = Bd[Bd.rho < 1].groupby(["rho", "n"]).agg(neff=("neff", "mean"), auc=("scope", "mean"), erm=("erm", "mean")).reset_index()
qB = collapse(cB.rename(columns={"n": "cap"}), "cap")
mac("SimNeffMae", f3((qB.auc - qB.pred_neff).abs().mean())); mac("SimNaiveMae", f3((qB.auc - qB.pred_naive).abs().mean()))

NAME = {"ct": "CT", "camelyon": "Histology", "isic": "Dermoscopy", "fundus": "Fundus", "smdg": "Glaucoma", "cxr": "Chest X-ray"}
cells, qs = [], []
for k in NAME:
    f = f"results/neff_{k}.csv"
    if not os.path.exists(f):
        print("missing", f); continue
    d = pd.read_csv(f); d = d[d.method == "scope_rev"]
    c = d.groupby(["rho", "cap"]).agg(neff=("neff", "mean"), auc=("auc", "mean")).reset_index(); c["data"] = k
    cells.append(c)
    q = collapse(c, "cap"); q["data"] = k; qs.append(q)
    mac(f"{NAME[k]}NeffMae", f3((q.auc - q.pred_neff).abs().mean())); mac(f"{NAME[k]}NaiveMae", f3((q.auc - q.pred_naive).abs().mean()))
C = pd.concat(cells); Q = pd.concat(qs); C.to_csv("results/neff_cells.csv", index=False); Q.to_csv("results/neff_pred.csv", index=False)
mac("RealNeffMae", f3((Q.auc - Q.pred_neff).abs().mean())); mac("RealNaiveMae", f3((Q.auc - Q.pred_naive).abs().mean()))
mac("RealNCells", str(len(Q))); mac("RealNBetter", str(int(((Q.auc - Q.pred_neff).abs() < (Q.auc - Q.pred_naive).abs()).sum())))
mac("RealNData", str(Q.data.nunique()))
print(Q.round(3).to_string())

with open("tables/numbers_th.tex", "w") as fh:
    for k in sorted(M):
        fh.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(M)

# ---------------- figure
plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})
fig, ax = plt.subplots(2, 1, figsize=(3.5, 4.1))
a = ax[0]
a.plot([0.74, 0.86], [0.74, 0.86], color="0.6", lw=0.8, ls="--", zorder=0)
a.scatter(cA.pred_erm, cA.erm, s=14, color="#E69F00", edgecolor="white", lw=0.4, label="ERM")
a.scatter(cA.pred_scope, cA.scope, s=14, color="#0072B2", edgecolor="white", lw=0.4, label="SCOPE-v2")
a.set_xlabel("Predicted AUC"); a.set_ylabel("Observed AUC"); a.set_title("(a) Simulation", loc="left", fontsize=8)
a.legend(frameon=False, loc="upper left")
b = ax[1]
order = ["fundus", "isic", "ct", "camelyon", "smdg", "cxr"]
E = Q.assign(e1=(Q.auc - Q.pred_neff).abs(), e2=(Q.auc - Q.pred_naive).abs()).groupby("data")[["e1", "e2"]].mean()
ypos = np.arange(len(order))[::-1]
for yy, k in zip(ypos, order):
    b.plot([E.loc[k, "e1"], E.loc[k, "e2"]], [yy, yy], color="0.8", lw=1.2, zorder=0)
b.scatter([E.loc[k, "e1"] for k in order], ypos, s=22, color="#0072B2", zorder=2, label="Predicted from $n_{\mathrm{eff}}$")
b.scatter([E.loc[k, "e2"] for k in order], ypos, s=22, color="white", edgecolor="#D55E00", lw=1.0, zorder=2, label="Confounding ignored")
b.set_yticks(ypos); b.set_yticklabels([NAME[k] for k in order])
b.set_xlim(0, 0.04); b.set_xticks([0, 0.01, 0.02, 0.03, 0.04]); b.set_xlabel("Mean absolute error of the predicted AUC")
b.set_title("(b) Real collections, controlled confounding", loc="left", fontsize=8)
b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.32), ncol=2, handletextpad=0.3, columnspacing=1.0)
fig.tight_layout(h_pad=1.0)
fig.savefig("figures/fig_theory.pdf"); fig.savefig("figures/fig_theory.png", dpi=200)
