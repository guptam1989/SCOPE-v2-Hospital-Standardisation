"""Generate LaTeX tables and audit numbers for the manuscript from result files only.
Writes manuscript/tables/{ct_sources,cnn,loso}.tex and results/audit_ct.json.
usage: make_tables.py   (run from ~/fragmm)"""
import os, sys, json, glob
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, os.path.dirname(__file__))
from deconf import load_ct

T = "tables"; os.makedirs(T, exist_ok=True)
NAME = {"Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC", "CCCCII": "CC-CCII"}
nm = lambda s: NAME.get(s, s)

# ---------------------------------------------------------------- CT audit: sources x classes, source predictability
audit = {}
for enc in ["dinov2", "bclip"]:
    X, y, s = load_ct(f"features/largect_{enc}.npz,features/ccccii_{enc}.npz")
    if enc == "dinov2":
        tab = pd.crosstab(pd.Series(s, name="src"), pd.Series(y, name="cls"))
        tab = tab.reindex(columns=["COVID", "CAP", "Normal"], fill_value=0)
        tab["Total"] = tab.sum(1)
        tab = tab.sort_values("Total", ascending=False)
        tab.loc["Total"] = tab.sum(0)
        audit["n_patients"] = int(tab.loc["Total", "Total"]); audit["n_sources"] = int(len(tab) - 1)
        audit["table"] = tab.astype(int).to_dict()
        with open(f"{T}/ct_sources.tex", "w") as f:
            f.write("\\begin{tabular}{lrrrr}\n\\toprule\nSource & COVID-19 & CAP & Normal & Total \\\\\n\\midrule\n")
            for src, r in tab.iterrows():
                if src == "Total":
                    f.write("\\midrule\n")
                f.write(f"{nm(src)} & {r.COVID} & {r.CAP} & {r.Normal} & {r.Total} \\\\\n")
            f.write("\\bottomrule\n\\end{tabular}\n")
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=4000))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    ps = cross_val_predict(clf, X, s, cv=cv)
    audit[f"src_acc_{enc}"] = float((ps == s).mean())
    audit[f"src_bacc_{enc}"] = float(balanced_accuracy_score(s, ps))
    audit["src_majority"] = float(pd.Series(s).value_counts(normalize=True).iloc[0])
    # source predictability within the COVID class only (cannot be explained by the label)
    m = y == "COVID"; keep = pd.Series(s[m]).map(pd.Series(s[m]).value_counts()) >= 10
    Xc, sc_ = X[m][keep.values], s[m][keep.values]
    pc = cross_val_predict(clf, Xc, sc_, cv=cv)
    audit[f"src_bacc_covidonly_{enc}"] = float(balanced_accuracy_score(sc_, pc))
    audit["covidonly_n_sources"] = int(len(set(sc_)))
json.dump(audit, open("results/audit_ct.json", "w"), indent=1)
print(json.dumps(audit, indent=1))

# ---------------------------------------------------------------- fine-tuned networks
cnn = pd.concat([pd.read_csv(p) for p in sorted(glob.glob("results/cnn_shortcut_s*.csv"))])
g = cnn.groupby(["model", "protocol"])
agg = g.agg(["mean", "std"])
stats = pd.read_csv("results/stats_matched.csv") if os.path.exists("results/stats_matched.csv") else None
PROT = [("slice", "Random slice"), ("patient", "Patient"), ("loso_Morozov", "Held-out MosMedData"),
        ("loso_Rahimzadeh", "Held-out COVID-CTset"), ("loso_SPGC", "Held-out SPGC")]
with open(f"{T}/cnn.tex", "w") as f:
    f.write("\\begin{tabular}{llccc}\n\\toprule\nSplit & Model & Slice acc. & Patient bAcc & Patient AUC \\\\\n\\midrule\n")
    for k, (p, lab) in enumerate(PROT):
        for j, mdl in enumerate(["ida", "resnet50"]):
            if (mdl, p) not in agg.index:
                continue
            r = agg.loc[(mdl, p)]
            cell = lambda c: f"{r[(c, 'mean')]:.3f} $\\pm$ {r[(c, 'std')]:.3f}"
            f.write(f"{lab if j == 0 else ''} & {'IDA' if mdl == 'ida' else 'ResNet-50'} & {cell('slice_acc')} & "
                    f"{cell('patient_bacc')} & {cell('patient_auc')} \\\\\n")
        if k < len(PROT) - 1:
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print(agg[[("slice_acc", "mean"), ("slice_acc", "std"), ("patient_bacc", "mean"), ("patient_auc", "mean"), ("patient_auc", "std")]].round(3))
if stats is not None:
    print(stats.to_string())

# ---------------------------------------------------------------- LOSO of linear strategies
MN = {"erm": "ERM", "rw": "Re-weighting", "erase": "Source erasure", "wisce": "WISCE"}
rows = []
for enc, el in [("dinov2", "DINOv2"), ("bclip", "BiomedCLIP")]:
    J = json.load(open(f"results/final_deconf_{enc}.json"))["loso"]
    for src, d in J.items():
        for mth, v in d.items():
            rows.append(dict(enc=el, src=src, method=mth, auc=v["auc"], bacc=v["bacc"], n=v["n"]))
L = pd.DataFrame(rows)
L.to_csv("results/loso_linear.csv", index=False)
srcs = ["Morozov", "Rahimzadeh", "SPGC", "CCCCII"]
with open(f"{T}/loso.tex", "w") as f:
    f.write("\\begin{tabular}{ll" + "c" * len(srcs) + "}\n\\toprule\n")
    f.write("Encoder & Strategy & " + " & ".join(nm(s) for s in srcs) + " \\\\\n\\midrule\n")
    for k, el in enumerate(["DINOv2", "BiomedCLIP"]):
        sub = L[L.enc == el]
        best = sub.groupby("src").auc.max()
        for j, mth in enumerate(MN):
            cells = []
            for s in srcs:
                r = sub[(sub.src == s) & (sub.method == mth)]
                if len(r) == 0:
                    cells.append("--"); continue
                a, b = r.auc.iloc[0], r.bacc.iloc[0]
                txt = f"{a:.3f} ({b:.3f})"
                cells.append(f"\\textbf{{{a:.3f}}} ({b:.3f})" if np.isclose(a, best[s]) else txt)
            f.write(f"{el if j == 0 else ''} & {MN[mth]} & " + " & ".join(cells) + " \\\\\n")
        if k == 0:
            f.write("\\midrule\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print(L.pivot_table(index=["enc", "method"], columns="src", values=["auc", "bacc"]).round(3).to_string())
