"""Threshold calibration with a small labelled set from the new hospital (matched held-out comparison).
For each held-out hospital and model, k cases per class are drawn as a calibration set, the threshold that
maximises Youden's J on them is chosen, and balanced accuracy is measured on the remaining cases only.
Repeated 200 times. CNN predictions are averaged over seeds as in stats_scope.py.
Writes results/calib.csv, tables/calib.tex and tables/numbers_calib.tex.
usage: calib.py   (run from ~/fragmm)"""
import glob, os
import numpy as np, pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_curve

BS = chr(92)
SITES = {"Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC"}
MODELS = [("cnn_ida", "IDA, fine-tuned", "Ida"), ("cnn_resnet50", "ResNet-50, fine-tuned", "Res"),
          ("probe_bclip", "ERM probe (BiomedCLIP)", "Probe"), ("scope_roi", "SCOPE", "Scope"),
          ("scope_sel_roi", "SCOPE-S", "ScopeSel")]


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    return thr[int(np.argmax(tpr - fpr))]


rows = []
for site in SITES:
    for m, _, _ in MODELS:
        fs = glob.glob(f"results/preds/{m}_loso_{site}_*.csv")
        if not fs:
            continue
        P = pd.concat([pd.read_csv(f, index_col=0) for f in fs]).groupby(level=0).mean()
        y, p = P.y.values.astype(int), P.p.values
        rows.append(dict(site=site, model=m, k=0, bacc=balanced_accuracy_score(y, p > 0.5), sd=0.0))
        for k in (5, 10):
            rng = np.random.default_rng(0); b = []
            for _ in range(200):
                cal = np.concatenate([rng.choice(np.where(y == c)[0], k, replace=False) for c in (0, 1)])
                rest = np.setdiff1d(np.arange(len(y)), cal)
                t = youden_threshold(y[cal], p[cal])
                b.append(balanced_accuracy_score(y[rest], p[rest] >= t))
            rows.append(dict(site=site, model=m, k=k, bacc=float(np.mean(b)), sd=float(np.std(b))))
R = pd.DataFrame(rows)
R.to_csv("results/calib.csv", index=False)
print(R.round(3).to_string())

L = [BS + "begin{tabular}{l" + "ccc" * 1 + "}", BS + "toprule",
     "Model & " + " & ".join(SITES.values()) + f" {BS}{BS}", BS + "midrule"]
for m, mn, _ in MODELS:
    if m not in set(R.model):
        continue
    cells = []
    for site in SITES:
        r = R[(R.site == site) & (R.model == m)].set_index("k")
        cells.append(f"{r.loc[0, 'bacc']:.3f} / {r.loc[10, 'bacc']:.3f}" if 10 in r.index else "--")
    L.append(f"{mn} & " + " & ".join(cells) + f" {BS}{BS}")
L += [BS + "bottomrule", BS + "end{tabular}"]
open("tables/calib.tex", "w").write("\n".join(L) + "\n")

KEY = {"Morozov": "Mosmed", "Rahimzadeh": "Ctset", "SPGC": "Spgc"}
with open("tables/numbers_calib.tex", "w") as f:
    for _, r in R.iterrows():
        tag = dict((a, c) for a, _, c in MODELS)[r.model]
        kk = {0: "Fixed", 5: "KFive", 10: "KTen"}[r.k]
        f.write(f"{BS}newcommand{{{BS}cal{tag}{KEY[r.site]}{kk}}}{{{r.bacc:.3f}}}\n")
    for m, _, tag in MODELS:
        for k, kk in [(0, "Fixed"), (5, "KFive"), (10, "KTen")]:
            v = R[(R.model == m) & (R.k == k)].bacc
            if len(v):
                f.write(f"{BS}newcommand{{{BS}calMean{tag}{kk}}}{{{v.mean():.3f}}}\n")
