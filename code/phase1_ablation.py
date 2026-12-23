"""Audit v5 analyses on cached features (CPU only).

1. Phase-1 ablation: SCOPE-v2 and ERM on raw versus harmonised input, with the encoders that exist for both
   variants, same LOSO folds as carp.py / baselines.py. Paired bootstrap of the mean over held-out sites of
   [AUC(harmonised) - AUC(raw)], resampling cases within every site (B = 2000).
2. Exploratory label-free predictor of benefit: for every LOSO fold of the main analysis, the offset of the
   unseen site from the pooled training mean in training-standardised units, averaged over encoders, against
   the AUC gain of SCOPE-v2 over ERM. Spearman correlation over all folds of the four modalities.
Writes results/phase1_ablation.csv, results/offset_pred.csv, tables/v2_phase1.tex, tables/numbers_p1.tex.
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats as st
os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from baselines import ens
from deconf import score
from scope import load_feats

POS = {"ct": "COVID", "camelyon": "tumor", "isic": "malignant", "fundus": "referable"}
CONF = [("ct", "Chest CT", "roi", "raw", "medsiglip,bclip"),
        ("camelyon", "Histopathology", "stain", "raw", "uni2,phikon2,medsiglip,bclip"),
        ("isic", "Dermoscopy", "sog", "raw", "medsiglip,bclip"),
        ("fundus", "Fundus", "fov", "raw", "medsiglip,bclip")]
B = 2000


def avail(kind, var, encs):
    out = []
    for e in encs.split(","):
        fs = [f"features/largect_{var}_{e}.npz", f"features/ccccii_{var}_{e}.npz"] if kind == "ct" else [f"features/{kind}_{var}_{e}.npz"]
        if all(os.path.exists(f) for f in fs):
            out.append(e)
    return out


def load(kind, var, encs):
    os.environ["ENCS"] = ",".join(encs)
    return load_feats(kind, var)


def auc1(y, p):
    r = st.rankdata(p); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def mauc(yte, P, classes):
    a = [auc1(yte == c, P[:, i]) for i, c in enumerate(classes) if 0 < (yte == c).sum() < len(yte)]
    return float(np.mean(a))


def folds(y, s):
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20:
            continue
        yield v, te, ~te & np.isin(y, list(set(y[te])))


def fmt(x):
    return f"${x:+.3f}$"


def pv(p):
    return "<0.001" if p < 0.001 else f"={p:.3f}"


rng = np.random.default_rng(0)
rows, M = [], {}
# ---------------- 1. Phase-1 ablation
for kind, name, hv, rv, encs in CONF:
    E = [e for e in avail(kind, hv, encs) if e in avail(kind, rv, encs)]
    if not E:
        print("skip", kind); continue
    Fh, yh, sh, _ = load(kind, hv, E); Fr, yr, sr, _ = load(kind, rv, E)
    assert len(yh) == len(yr) and (yh == yr).all() and (sh == sr).all(), f"rows differ for {kind}"
    y, s = yh, sh; classes = sorted(set(y))
    per = {}
    for v, te, tr in folds(y, s):
        cl = sorted(set(y[te]))
        P = {}
        for tag, F in (("harm", Fh), ("raw", Fr)):
            for mode in ("erm", "srcnorm"):
                P[(tag, mode)] = ens(F, E, tr, te, y, s, classes, mode)
        per[v] = (y[te], P)
        for (tag, mode), p in P.items():
            rows.append(dict(data=name, site=v, input=tag, method=mode, encs="+".join(E), **score(y[te], p, classes)))
    # paired bootstrap of the mean site difference, harmonised minus raw, for each method
    for mode in ("srcnorm", "erm"):
        obs = np.mean([mauc(yt, P[("harm", mode)], classes) - mauc(yt, P[("raw", mode)], classes) for yt, P in per.values()])
        bs = []
        for _ in range(B):
            d = []
            for yt, P in per.values():
                i = rng.integers(0, len(yt), len(yt))
                if len(set(yt[i])) < 2:
                    continue
                d.append(mauc(yt[i], P[("harm", mode)][i], classes) - mauc(yt[i], P[("raw", mode)][i], classes))
            bs.append(np.mean(d))
        bs = np.array(bs); p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
        key = {"Chest CT": "Ct", "Histopathology": "Cam", "Dermoscopy": "Isic", "Fundus": "Fund"}[name] + {"srcnorm": "Scope", "erm": "Erm"}[mode]
        M[f"vpOne{key}Delta"] = fmt(obs); M[f"vpOne{key}Lo"] = fmt(np.percentile(bs, 2.5)); M[f"vpOne{key}Hi"] = fmt(np.percentile(bs, 97.5)); M[f"vpOne{key}P"] = pv(p)
    print(name, E, {k: v for k, v in M.items() if k.startswith("vpOne" + key[:3])}, flush=True)

df = pd.DataFrame(rows); df.to_csv("results/phase1_ablation.csv", index=False)
A = df.groupby(["data", "input", "method"])[["auc", "bacc"]].mean().round(3)
print(A.to_string())
DN = {"Chest CT": "Ct", "Histopathology": "Cam", "Dermoscopy": "Isic", "Fundus": "Fund"}
with open("tables/v2_phase1.tex", "w") as f:
    f.write("\\begin{tabular}{llcccc}\n\\toprule\nData & Encoders & \\multicolumn{2}{c}{ERM} & \\multicolumn{2}{c}{SCOPE-v2} \\\\\n")
    f.write(" & & raw & Phase~1 & raw & Phase~1 \\\\\n\\midrule\n")
    for name in [c[1] for c in CONF]:
        if name not in A.index.get_level_values(0):
            continue
        g = lambda i, m, k: A.loc[(name, i, m), k]
        encs = df[df.data == name].encs.iloc[0].replace("medsiglip", "MedSigLIP").replace("bclip", "BiomedCLIP").replace("uni2", "UNI2-h").replace("phikon2", "Phikon-v2").replace("+", ", ")
        f.write(f"{name} & {encs} & {g('raw','erm','auc'):.3f} & {g('harm','erm','auc'):.3f} & {g('raw','srcnorm','auc'):.3f} & {g('harm','srcnorm','auc'):.3f} \\\\\n")
        k = DN[name]
        for i, m in (("raw", "erm"), ("harm", "erm"), ("raw", "srcnorm"), ("harm", "srcnorm")):
            M[f"vpOne{k}{'Raw' if i == 'raw' else 'Harm'}{'Erm' if m == 'erm' else 'Scope'}Auc"] = f"{g(i, m, 'auc'):.3f}"
    f.write("\\bottomrule\n\\end{tabular}\n")

# ---------------- 2. label-free offset statistic versus gain
MAIN = [("ct", "Chest CT", "roi", "medsiglip,bclip"), ("camelyon", "Histopathology", "stain", "uni2,phikon2,medsiglip,bclip"),
        ("isic", "Dermoscopy", "sog", "medsiglip,bclip"), ("fundus", "Fundus", "fov", "medsiglip,bclip")]
orows = []
for kind, name, var, encs in MAIN:
    E = avail(kind, var, encs); F, y, s, _ = load(kind, var, E); classes = sorted(set(y))
    for v, te, tr in folds(y, s):
        off, spread = [], []
        for e in E:
            X = F[e]; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Z = (X - mu) / sd; d = Z.shape[1]
            off.append(np.linalg.norm(Z[te].mean(0)) / np.sqrt(d))
            spread.append(np.mean([np.linalg.norm(Z[tr & (s == u)].mean(0)) / np.sqrt(d) for u in np.unique(s[tr])]))
        pe = ens(F, E, tr, te, y, s, classes, "erm"); pS = ens(F, E, tr, te, y, s, classes, "srcnorm")
        orows.append(dict(data=name, site=v, offset=float(np.mean(off)), train_spread=float(np.mean(spread)),
                          gain=score(y[te], pS, classes)["auc"] - score(y[te], pe, classes)["auc"]))
O = pd.DataFrame(orows); O.to_csv("results/offset_pred.csv", index=False); print(O.round(3).to_string())
for col, tag in (("offset", "Off"), ("train_spread", "Spread")):
    r, p = st.spearmanr(O[col], O.gain)
    M[f"vpOne{tag}Rho"] = f"{r:.2f}"; M[f"vpOne{tag}P"] = pv(p)
    print(col, "spearman", round(r, 3), p)
M["vpOneOffN"] = str(len(O))
oc = O[O.data != "Chest CT"]
r, p = st.spearmanr(oc.offset, oc.gain); M["vpOneOffRhoNoCt"] = f"{r:.2f}"; M["vpOneOffPNoCt"] = pv(p)
with open("tables/numbers_p1.tex", "w") as f:
    for k in sorted(M):
        f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print("macros", len(M))
