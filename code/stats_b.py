"""Statistics, table and figure for the Option-B baselines and the test-batch sensitivity of SCOPE-v2.
Reads results/base_preds/*.npz and results/base_<kind>_sens.csv.
Writes tables/v2_base.tex, tables/numbers_b.tex (macros \\vb...), figures/fig_sens.pdf, results/v2_base.csv."""
import glob, os, re
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

B = 2000
rng = np.random.default_rng(1)
MAC = {}
W = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}


def mac(name, val):
    name = re.sub(r"[^A-Za-z0-9]", "", name)
    MAC["".join(W.get(c, c) for c in name)] = val


def _auc1(t, x):
    from scipy.stats import rankdata
    r = rankdata(x); n1 = t.sum(); n0 = len(t) - n1
    return (r[t].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auc(y, P, classes):
    a = [_auc1(y == c, P[:, j]) for j, c in enumerate(classes) if 0 < (y == c).sum() < len(y)]
    return float(np.mean(a))


def bacc(y, P, classes):
    return float(balanced_accuracy_score(y, np.array(classes)[P.argmax(1)]))


def holm(ps):
    o = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1, (len(ps) - r) * ps[i])); out[i] = run
    return out


SCOPE = "srcnorm_ens"
DATA = {"Ct": ("ct_roi", None), "Cam": ("camelyon_stain", "features/camelyon_stain_uni2.npz"),
        "Isic": ("isic_sog", None), "Fund": ("fundus_fov", None)}
DN = {"Ct": "CT", "Cam": "Histology", "Isic": "Dermoscopy", "Fund": "Fundus"}
NM = {"srcnorm_ens": "SCOPE-v2", "erm_ens": "ERM (same experts)", "adabn_ens": "AdaBN (test-batch norm.)",
      "combat_ens": "ComBat (empirical Bayes)", "coral_ens": "CORAL", "tent_ens": "TENT",
      "erm+em_ens": "ERM + EM prior correction", "srcnorm+em_ens": "SCOPE-v2 + EM prior correction",
      "mlp_concat": "MLP head", "groupdro_concat": "GroupDRO head", "dann_concat": "DANN head",
      "zeroshot_medsiglip": "Zero-shot MedSigLIP", "zeroshot_bclip": "Zero-shot BiomedCLIP"}
rows, sig = [], []
for tag, (pref, featf) in DATA.items():
    files = sorted(glob.glob(f"results/base_preds/{pref}_*.npz"))
    if not files:
        continue
    pidmap = None
    if featf:
        d = np.load(featf, allow_pickle=True); pidmap = (d["src"].astype(str), d["pid"].astype(str))
    per = {}
    for f in files:
        v = f[len(f"results/base_preds/{pref}_"):-4]
        z = np.load(f, allow_pickle=True)
        per[v] = {k: z[k] for k in z.files if k not in ("y", "classes", "pid")}
        y, c = z["y"], list(z["classes"])
        cl = (np.array([p.split(":")[0] + ":" + p.split(":")[1] for p in pidmap[1][pidmap[0] == v]]) if pidmap is not None
              else np.arange(len(y)))
        per[v]["_"] = (y, c, cl)
    meths = [k for k in NM if all(k in per[v] for v in per)]
    for k in meths:
        a = np.mean([auc(per[v]["_"][0], per[v][k], per[v]["_"][1]) for v in per])
        b = np.mean([bacc(per[v]["_"][0], per[v][k], per[v]["_"][1]) for v in per])
        rows.append(dict(data=tag, method=k, auc=a, bacc=b))
        mac(f"vb{tag}{k}Auc", f"{a:.3f}"); mac(f"vb{tag}{k}Bacc", f"{b:.3f}")
    # hierarchical paired bootstrap of the mean AUC difference SCOPE-v2 minus each baseline (all sites per draw)
    idx = {v: (lambda u: [np.where(np.unique(per[v]["_"][2], return_inverse=True)[1] == j)[0] for j in range(len(u))])(np.unique(per[v]["_"][2])) for v in per}
    draws = []
    while len(draws) < B:
        dr = {}
        ok = True
        for v in per:
            g = idx[v]; ix = np.concatenate([g[j] for j in rng.integers(len(g), size=len(g))])
            if len(set(per[v]["_"][0][ix])) < len(set(per[v]["_"][0])):
                ok = False; break
            dr[v] = ix
        if ok:
            draws.append(dr)
    ps, ds = [], []
    comp = [k for k in meths if k != SCOPE]
    for k in comp:
        d0 = np.mean([auc(per[v]["_"][0], per[v][SCOPE], per[v]["_"][1]) - auc(per[v]["_"][0], per[v][k], per[v]["_"][1]) for v in per])
        dd = np.array([np.mean([auc(per[v]["_"][0][dr[v]], per[v][SCOPE][dr[v]], per[v]["_"][1]) -
                                auc(per[v]["_"][0][dr[v]], per[v][k][dr[v]], per[v]["_"][1]) for v in per]) for dr in draws])
        ps.append(max(min(1, 2 * min((dd <= 0).mean(), (dd >= 0).mean())), 1 / B)); ds.append((d0, *np.percentile(dd, [2.5, 97.5])))
    ph = holm(np.array(ps))
    for k, (d0, lo, hi), p in zip(comp, ds, ph):
        sig.append(dict(data=tag, method=k, d=d0, lo=lo, hi=hi, p_holm=p))
    mac(f"vb{tag}NBetter", str(sum((d[0] > 0) and p < 0.05 for d, p in zip(ds, ph))))
    mac(f"vb{tag}NWorse", str(sum((d[0] < 0) and p < 0.05 for d, p in zip(ds, ph))))
    mac(f"vb{tag}NComp", str(len(comp)))
    best = max(comp, key=lambda k: next(r["auc"] for r in rows if r["data"] == tag and r["method"] == k))
    mac(f"vb{tag}BestName", NM[best]); mac(f"vb{tag}BestAuc", f"{next(r['auc'] for r in rows if r['data'] == tag and r['method'] == best):.3f}")

R, S = pd.DataFrame(rows), pd.DataFrame(sig)
R.to_csv("results/v2_base.csv", index=False); S.to_csv("results/v2_base_sig.csv", index=False)
tags = [t for t in DN if (R.data == t).any()]
with open("tables/v2_base.tex", "w") as f:
    f.write("\\begin{tabular}{l" + "c" * len(tags) + "}\n\\toprule\nMethod & " + " & ".join(DN[t] for t in tags) + " \\\\\n\\midrule\n")
    for k in NM:
        cells = []
        for t in tags:
            r = R[(R.data == t) & (R.method == k)]
            if not len(r):
                cells.append("--"); continue
            mark = ""
            if k != SCOPE:
                q = S[(S.data == t) & (S.method == k)].iloc[0]
                mark = "$^{\\downarrow}$" if (q.p_holm < 0.05 and q.d > 0) else ("$^{\\uparrow}$" if q.p_holm < 0.05 else "")
            cells.append(f"{r.auc.iloc[0]:.3f} / {r.bacc.iloc[0]:.3f}{mark}")
        f.write(f"{NM[k]} & " + " & ".join(cells) + " \\\\\n")
        if k in ("srcnorm_ens", "srcnorm+em_ens", "dann_concat"):
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------------------------------------------------------- sensitivity to the unlabelled test batch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
KN = {"Ct": "ct", "Cam": "camelyon", "Isic": "isic", "Fund": "fundus"}
SD = {t: pd.read_csv(f"results/base_{KN[t]}_sens.csv") for t in tags if os.path.exists(f"results/base_{KN[t]}_sens.csv")}
if SD:
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.2))
    col = {"Ct": "#257DE0", "Cam": "#00B894", "Isic": "#F47230", "Fund": "#8E44AD"}
    for t, d in SD.items():
        n = d[d.kind == "n_t"]
        full = n.groupby("site").x.max()
        n = n[n.x < n.site.map(full)]
        rel = n.merge(d[(d.kind == "n_t")].loc[lambda q: q.x == q.site.map(full)][["site", "auc"]].rename(columns={"auc": "full"}), on="site")
        rel["drop"] = rel.auc - rel.full
        g = rel.groupby("x")["drop"].agg(["mean", "std"])
        ax[0].errorbar(g.index, g["mean"], yerr=g["std"], marker="o", ms=3, lw=1.5, capsize=2, color=col[t], label=DN[t])
        for nt in (10, 25, 50):
            if nt in g.index:
                mac(f"vbSens{t}NtDrop{nt}", f"{g.loc[nt, 'mean']:+.3f}")
        for j, (m, ls) in enumerate((("auc", "-"), ("bacc", "-"))):
            a = d[d.kind == "prev_scope"].groupby("x")[m].mean(); e = d[d.kind == "prev_erm"].groupby("x")[m].mean()
            if len(a):
                ax[1 + j].plot(a.index, a.values, marker="o", ms=3, lw=1.5, color=col[t], label=f"{DN[t]} SCOPE-v2")
                ax[1 + j].plot(e.index, e.values, marker="s", ms=3, lw=1.2, ls="--", color=col[t], alpha=0.7, label=f"{DN[t]} ERM")
                for pi in (0.1, 0.5, 0.9):
                    if pi in a.index:
                        mac(f"vbSens{t}Prev{int(pi * 100)}{m}Scope", f"{a[pi]:.3f}"); mac(f"vbSens{t}Prev{int(pi * 100)}{m}Erm", f"{e[pi]:.3f}")
    ax[0].axhline(0, color="#999", lw=0.8); ax[0].set_xscale("log"); ax[0].set_xlabel("unlabelled cases used, $n_t$"); ax[0].set_ylabel("AUC change vs. all cases")
    ax[1].set_xlabel("prevalence in the test batch"); ax[1].set_ylabel("AUC")
    ax[2].set_xlabel("prevalence in the test batch"); ax[2].set_ylabel("balanced accuracy")
    ax[0].legend(frameon=False, fontsize=6)
    from matplotlib.lines import Line2D
    ax[2].legend([Line2D([], [], color="#444", lw=1.5, marker="o", ms=3), Line2D([], [], color="#444", lw=1.2, ls="--", marker="s", ms=3)], ["SCOPE-v2", "ERM"], frameon=False, fontsize=6, loc="lower right")
    fig.tight_layout(); os.makedirs("figures", exist_ok=True); fig.savefig("figures/fig_sens.pdf"); fig.savefig("figures/fig_sens.png", dpi=150)

with open("tables/numbers_b.tex", "w") as f:
    for k, v in sorted(MAC.items()):
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(R.round(3).to_string()); print(S.round(3).to_string()); print("macros", len(MAC))
