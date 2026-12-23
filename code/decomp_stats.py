"""Statistics of the gain decomposition (E1) and the power analysis (E2), PLAN_decomposition_power.md.

usage (from ~/fragmm): decomp_stats.py
reads  results/decomp_<kind>.csv, results/decomp_<kind>_boot.csv, results/decomp_preds/*.npz, results/decomp_run1/,
       results/rev_<kind>.json, results/power_summary.csv, results/power_curve.csv, results/power_sites.csv
writes results/decomp_bacc_boot.csv, results/decomp_pooled.csv, results/decomp_checks.csv,
       tables/numbers_dc.tex, tables/numbers_pw.tex, tables/rev_decomp_col.tex, tables/sup_decomp.tex
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from power import n_needed

KINDS = ["ct", "camelyon", "isic", "fundus", "smdg", "cxr"]
TAG = {"ct": "Ct", "camelyon": "Cam", "isic": "Isic", "fundus": "Fun", "smdg": "Smdg", "cxr": "Cxr"}
NAME = {"ct": "CT", "camelyon": "Histology", "isic": "Dermoscopy", "fundus": "Fundus", "smdg": "Glaucoma", "cxr": "Chest X-ray"}
VAR = ["full", "centre", "scale", "train_only", "test_only", "mixed_only"]
VTAG = {"full": "Full", "centre": "Centre", "scale": "Scale", "train_only": "Train", "test_only": "Test", "mixed_only": "Mixed"}
VNAME = {"full": "Full layer (SCOPE-v2)", "centre": "Centring only", "scale": "Scaling only",
         "train_only": "Training side only", "test_only": "Test side only", "mixed_only": "Two-class hospitals only"}
PAIRS = [(v, "erm") for v in VAR] + [("full", v) for v in VAR[1:]]
B = 2000
NJ = int(os.environ.get("NCPUS", "1"))


def bacc(y, P, classes):
    pred = np.asarray(classes)[P.argmax(1)]
    return float(np.mean([np.mean(pred[y == c] == c) for c in classes if (y == c).any()]))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j])); adj[j] = run
    return adj


def load_preds(kind):
    per = {}
    for f in sorted(glob.glob(f"results/decomp_preds/{kind}_*.npz")):
        d = np.load(f, allow_pickle=True)
        site = os.path.basename(f)[len(kind) + 1:-4]
        y, g, cl = d["y"].astype(str), d["g"].astype(str), list(d["classes"].astype(str))
        ug, inv = np.unique(g, return_inverse=True)
        members = None if len(ug) == len(g) else [np.where(inv == i)[0] for i in range(len(ug))]
        per[site] = (y, members, {k: d[k] for k in ["erm"] + VAR}, cl)
    return per


def boot_pair(kind, per, a, b):
    rng = np.random.default_rng(1)
    site = {v: bacc(y, P[a], cl) - bacc(y, P[b], cl) for v, (y, mem, P, cl) in per.items()}
    bs = []
    for _ in range(B):
        d = []
        for y, mem, P, cl in per.values():
            if mem is None:
                idx = rng.integers(0, len(y), len(y))
            else:
                idx = np.concatenate([mem[i] for i in rng.integers(0, len(mem), len(mem))])
            if len(set(y[idx])) < 2:
                continue
            d.append(bacc(y[idx], P[a][idx], cl) - bacc(y[idx], P[b][idx], cl))
        bs.append(np.mean(d))
    bs = np.array(bs)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return dict(kind=kind, a=a, b=b, delta=float(np.mean(list(site.values()))), lo=np.percentile(bs, 2.5),
                hi=np.percentile(bs, 97.5), p=1.0 / B if p == 0 else p)


def wil(d):
    d = np.asarray(d, float)
    return float(stats.wilcoxon(d).pvalue) if np.any(np.abs(d) > 1e-12) else 1.0


def sg(x):
    return f"${x:+.3f}$"


def r3(p):  # round half up, so that a Holm-adjusted 11 x 0.0005 = 0.0055 is shown as 0.006 and never understated
    return float(np.floor(p * 1000 + 0.5 + 1e-9) / 1000)


def pf(p):
    return "<0.001" if p < 0.001 else f"={r3(p):.3f}"


def pc(p):
    return "$<$0.001" if p < 0.001 else f"{r3(p):.3f}"


def main():
    D = pd.concat([pd.read_csv(f"results/decomp_{k}.csv", dtype={"site": str}) for k in KINDS], ignore_index=True)

    # ---- checks: the rerun reproduces the first run, and the full variant reproduces scope_rev
    chk = []
    for k in KINDS:
        a = D[D.kind == k].set_index("site")
        f1 = f"results/decomp_run1/decomp_{k}.csv"
        rep = np.nan
        if os.path.exists(f1):
            b = pd.read_csv(f1, dtype={"site": str}).set_index("site").loc[a.index]
            rep = max(float(np.abs(a[v] - b[v]).max()) for v in ["erm"] + VAR)
        r = json.load(open(f"results/rev_{k}.json"))
        full = max(abs(a.loc[s, "full"] - r[s]["scope_rev"]["auc"]) for s in a.index)
        erm = max(abs(a.loc[s, "erm"] - r[s]["erm_rev"]["auc"]) for s in a.index)
        chk.append(dict(kind=k, n_sites=len(a), n_ungated=int((~a.gated.astype(bool)).sum()),
                        max_abs_rerun_auc=rep, max_abs_full_vs_scope_rev=full, max_abs_erm_vs_erm_rev=erm))
    chk = pd.DataFrame(chk); chk.to_csv("results/decomp_checks.csv", index=False)
    print(chk.to_string(), flush=True)

    # ---- balanced-accuracy bootstrap from the saved predictions, Holm within each collection
    pers = {k: load_preds(k) for k in KINDS}
    rows = Parallel(n_jobs=NJ)(delayed(boot_pair)(k, pers[k], a, b) for k in KINDS for a, b in PAIRS)
    BB = pd.DataFrame(rows)
    BB["p_holm"] = np.concatenate([holm(BB[BB.kind == k].p.values) for k in KINDS])
    BB.to_csv("results/decomp_bacc_boot.csv", index=False)
    BA = pd.concat([pd.read_csv(f"results/decomp_{k}_boot.csv")[["kind", "a", "b", "delta", "lo", "hi", "p", "p_holm"]]
                    for k in KINDS], ignore_index=True)

    # ---- pooled over all test hospitals
    tot = (D.full - D.erm).mean()
    pool = []
    for a, b in PAIRS:
        da = D[a] - D[b]; db = D["bacc_" + a] - D["bacc_" + b]
        sa = BA[(BA.a == a) & (BA.b == b)]; sb = BB[(BB.a == a) & (BB.b == b)]
        pool.append(dict(a=a, b=b, n=len(D), d_auc=da.mean(), med_auc=da.median(), p_auc=wil(da),
                         share=da.mean() / tot if b == "erm" else np.nan, d_bacc=db.mean(), p_bacc=wil(db),
                         auc_up=int(((sa.p_holm < 0.05) & (sa.delta > 0)).sum()), auc_down=int(((sa.p_holm < 0.05) & (sa.delta < 0)).sum()),
                         bacc_up=int(((sb.p_holm < 0.05) & (sb.delta > 0)).sum()), bacc_down=int(((sb.p_holm < 0.05) & (sb.delta < 0)).sum()),
                         d_auc_2cls=da[D.n_classes == 2].mean(), d_auc_3cls=da[D.n_classes == 3].mean()))
    PO = pd.DataFrame(pool); PO.to_csv("results/decomp_pooled.csv", index=False)
    print(PO.round(4).to_string(), flush=True)

    # ---- macros
    M = {"vdNSites": str(len(D)), "vdNColl": str(len(KINDS)), "vdNUngated": str(int(chk.n_ungated.sum())),
         "vdMaxRerun": f"{np.nanmax(chk.max_abs_rerun_auc.values):.0e}" if chk.max_abs_rerun_auc.notna().any() else "n/a",
         "vdMaxFull": f"{chk.max_abs_full_vs_scope_rev.max():.3f}", "vdMaxErm": f"{chk.max_abs_erm_vs_erm_rev.max():.3f}", "vdNThreeCls": str(int((D.n_classes == 3).sum()))}
    for _, r in PO.iterrows():
        t = VTAG[r.a] + ("" if r.b == "erm" else "Vs" + VTAG[r.b])
        M[f"vdPool{t}Auc"] = sg(r.d_auc); M[f"vdPool{t}AucMed"] = sg(r.med_auc); M[f"vdPool{t}AucP"] = pf(r.p_auc)
        M[f"vdPool{t}Bacc"] = sg(r.d_bacc); M[f"vdPool{t}BaccP"] = pf(r.p_bacc)
        M[f"vdPool{t}AucUp"] = str(r.auc_up); M[f"vdPool{t}AucDown"] = str(r.auc_down)
        M[f"vdPool{t}BaccUp"] = str(r.bacc_up); M[f"vdPool{t}BaccDown"] = str(r.bacc_down)
        if r.b == "erm":
            M[f"vdPool{t}Share"] = f"${100 * r.share:.1f}$\\%"
            M[f"vdPool{t}AucTwo"] = sg(r.d_auc_2cls)
            if not np.isnan(r.d_auc_3cls):
                M[f"vdPool{t}AucThree"] = sg(r.d_auc_3cls)
    for src, lab in ((BA, "Auc"), (BB, "Bacc")):
        for _, r in src.iterrows():
            t = TAG[r.kind] + VTAG[r.a] + ("" if r.b == "erm" else "Vs" + VTAG[r.b]) + lab
            M["vd" + t] = sg(r.delta); M["vd" + t + "Lo"] = sg(r.lo); M["vd" + t + "Hi"] = sg(r.hi); M["vd" + t + "P"] = pf(r.p_holm)
    with open("tables/numbers_dc.tex", "w") as f:
        for k in sorted(M):
            f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")

    # ---- power macros (E2); the third effect is reported with the pooled SD (as planned) and with its own SD
    S = pd.read_csv("results/power_summary.csv").set_index("scope").loc["pooled"]
    C = pd.read_csv("results/power_curve.csv"); G = pd.read_csv("results/power_sites.csv").gain.values
    gl = np.delete(G, np.argmax(G))
    k80 = lambda s: int(C[(C.source == s) & (C.power >= 0.8)].K.min())
    pw40 = lambda s: float(C[(C.source == s) & (C.K == 40)].power.iloc[0])
    W = {"vwN": str(int(S.n_sites)), "vwMean": f"{S['mean']:.3f}", "vwMedian": f"{S['median']:.3f}", "vwSd": f"{S.sd:.3f}",
         "vwMde": f"{S.mde80:.3f}", "vwMeanWoMax": f"{S.mean_wo_max:.3f}", "vwWilcoxP": pf(S.wilcoxon_p),
         "vwNMean": str(int(S.n80_mean)), "vwNMedian": str(int(S.n80_median)), "vwNWoMaxOwn": str(int(S.n80_wo_max)),
         "vwNWoMaxPooled": str(int(n_needed(gl.mean(), S.sd))), "vwKEighty": str(k80("all")), "vwKEightyWoMax": str(k80("wo_max")),
         "vwPowForty": f"{pw40('all'):.2f}", "vwPowFortyWoMax": f"{pw40('wo_max'):.2f}",
         "vwMaxSite": f"{G.max():.3f}"}
    with open("tables/numbers_pw.tex", "w") as f:
        for k in sorted(W):
            f.write(f"\\newcommand{{\\{k}}}{{{W[k]}}}\n")
    print(W, flush=True)

    # ---- main-text table (single column): pooled changes against ERM
    with open("tables/rev_decomp_col.tex", "w") as f:
        f.write("\\begin{tabular}{lrrrrr}\n\\toprule\n")
        f.write("Variant & $\\Delta$AUC & $p$ & Share & $\\Delta$bAcc & $p$ \\\\\n\\midrule\n")
        for _, r in PO[PO.b == "erm"].iterrows():
            f.write(f"{VNAME[r.a]} & ${r.d_auc:+.3f}$ & {pc(r.p_auc)} & ${100 * r.share:.1f}$\\% & ${r.d_bacc:+.3f}$ & {pc(r.p_bacc)} \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")

    # ---- supplement table: per collection, change against ERM, Holm-significant entries marked
    with open("tables/sup_decomp.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * len(VAR) + "}\n\\toprule\n")
        f.write("Data & " + " & ".join(["Full", "Centre", "Scale", "Train", "Test", "Two-class"]) + " \\\\\n")
        for src, lab in ((BA, "AUC"), (BB, "Balanced accuracy")):
            f.write(f"\\midrule\n\\multicolumn{{{len(VAR) + 1}}}{{l}}{{\\emph{{{lab}}}}} \\\\\n")
            for k in KINDS:
                cells = []
                for v in VAR:
                    r = src[(src.kind == k) & (src.a == v) & (src.b == "erm")].iloc[0]
                    cells.append(f"${r.delta:+.3f}$" + ("$^{*}$" if r.p_holm < 0.05 else ""))
                f.write(f"{NAME[k]} & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(open("tables/rev_decomp_col.tex").read()); print(open("tables/sup_decomp.tex").read())


if __name__ == "__main__":
    main()
