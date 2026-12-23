"""All SCOPE-paper tables, figures and in-text numbers, generated only from result files.
Writes tables/*.tex, figures/fig_conf2.pdf, figures/fig_ablation.pdf and tables/numbers.tex (LaTeX macros).
usage: make_results.py   (run from ~/fragmm after all final_* jobs and stats_scope.py)"""
import json, os, glob
import numpy as np, pandas as pd, matplotlib
from scipy import stats as st
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("tables", exist_ok=True); os.makedirs("figures", exist_ok=True)
BS = chr(92)
NUM = {}


DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))


def fmt_p(p):
    """p-value for LaTeX math mode: 0.024, or 2.6\\times10^{-10}."""
    if p >= 1e-3:
        return f"{p:.3f}"
    m, e = f"{p:.1e}".split("e")
    return f"{m}{BS}times10^{{{int(e)}}}"


def num(name, v, fmt="{:.3f}"):
    name = "".join(DIG.get(ch, ch) for ch in name if ch.isalnum())   # LaTeX macro names: letters only
    NUM[name] = fmt.format(v) if not isinstance(v, str) else v
    return NUM[name]


SITE = {"Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "SPGC": "SPGC", "CCCCII": "CC-CCII",
        "H0": "Hospital 0", "H1": "Hospital 1", "H2": "Hospital 2", "H3": "Hospital 3", "H4": "Hospital 4"}
MNAME = {"scope": "SCOPE", "erm_bclip": "ERM (BiomedCLIP)", "erm_dom": "ERM (domain encoder)", "erm_dinov2": "ERM (DINOv2)",
         "erm_concat": "ERM (all encoders)", "rw_concat": "Re-weighting (all encoders)", "wisce_concat": "WISCE (all encoders)",
         "erase_concat": "Source erasure (all encoders)", "srcnorm_concat": "Source standardisation (all encoders)",
         "scope_valgate": "SCOPE, validation gate", "scope_nogate": "SCOPE, no gate", "scope_noSC": "SCOPE without Phases 3--4",
         "scope_v1": "SCOPE, first design", "scope_bclip": "SCOPE, BiomedCLIP only", "scope_dom": "SCOPE, domain encoder only",
         "scope_dinov2": "SCOPE, DINOv2 only", "scope_sel": "SCOPE-S, nested encoder selection"}


SHORT = {"erm_bclip": "ERM, BiomedCLIP", "erm_dom": "ERM, domain", "erm_concat": "ERM, all",
         "wisce_concat": "WISCE, all", "srcnorm_concat": "Standardisation, all", "scope": "SCOPE", "scope_sel": "SCOPE-S"}


def J(kind, var):
    p = f"results/final_{kind}_{var}.json"
    if not os.path.exists(p):
        return None
    res = json.load(open(p))["loso"]
    q = f"results/sel_{kind}_{var}.json"          # SCOPE-S extension run (same folds, same code path)
    if os.path.exists(q):
        for site, d in json.load(open(q))["loso"].items():
            if site in res and "scope_sel" in d:
                res[site]["scope_sel"] = d["scope_sel"]
    return res


def CONF(kind, var):
    p = f"results/final_{kind}_{var}_conf.csv"
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    q = f"results/sel_{kind}_{var}_conf.csv"
    if os.path.exists(q):
        e = pd.read_csv(q)
        d = pd.concat([d, e[e.method == "scope_sel"]])
    return d[d.method != "_cfg"]


# ------------------------------------------------------------------ 1. matched comparison against fine-tuned CNNs
S = pd.read_csv("results/stats_scope.csv")
ROWS = [("cnn_ida", "IDA, fine-tuned"), ("cnn_resnet50", "ResNet-50, fine-tuned"),
        ("cnn_roi_ida", "IDA, fine-tuned, Phase~1 input"), ("cnn_roi_resnet50", "ResNet-50, fine-tuned, Phase~1 input"),
        ("probe_bclip", "ERM probe (BiomedCLIP)"), ("erm_concat_roi", "ERM probe (all encoders, Phase~1)"),
        ("scope_raw", "SCOPE without Phase~1"),
        ("scope_roi", "SCOPE"), ("scope_sel_roi", "SCOPE-S")]
sites = ["Morozov", "Rahimzadeh", "SPGC"]
L = [BS + "begin{tabular}{l" + "c" * len(sites) + "}", BS + "toprule",
     "Model & " + " & ".join(SITE[s] for s in sites) + f" {BS}{BS}", BS + "midrule"]
for m, mn in ROWS:
    cells = []
    for s in sites:
        r = S[(S.site == s) & (S.model == m)]
        if len(r) == 0:
            cells.append("--"); continue
        r = r.iloc[0]
        star = "" if m == "scope_roi" or pd.isna(r.p_vs_ref) else ("$^{*}$" if r.p_vs_ref < 0.05 else "")
        a = f"{r.auc:.3f}"
        if m == "scope_roi":
            a = f"{BS}textbf{{{a}}}"
        cells.append(f"{a}{star} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]")
    L.append(f"{mn} & " + " & ".join(cells) + f" {BS}{BS}")
    if m in ("cnn_roi_resnet50",):
        L.append(BS + "midrule")
L += [BS + "bottomrule", BS + "end{tabular}"]
open("tables/matched2.tex", "w").write("\n".join(L) + "\n")
for s in sites:
    g = S[S.site == s].set_index("model")
    for m, tag in [("scope_roi", "Scope"), ("cnn_ida", "Ida"), ("cnn_resnet50", "Res"), ("probe_bclip", "Probe"),
                   ("cnn_roi_ida", "IdaRoi"), ("cnn_roi_resnet50", "ResRoi"), ("scope_raw", "ScopeRaw"), ("scope_sel_roi", "ScopeSel")]:
        if m in g.index:
            key = s.replace("Rahimzadeh", "Ctset").replace("Morozov", "Mosmed").replace("SPGC", "Spgc")
            num(f"auc{tag}{key}", g.loc[m, "auc"]); num(f"bacc{tag}{key}", g.loc[m, "bacc"])
            if not pd.isna(g.loc[m, "p_vs_ref"]):
                p = g.loc[m, "p_vs_ref"]
                num(f"p{tag}{key}", fmt_p(p))
for m, tag in [("scope_roi", "Scope"), ("cnn_ida", "Ida"), ("cnn_resnet50", "Res"), ("probe_bclip", "Probe"), ("scope_sel_roi", "ScopeSel")]:
    num(f"meanAuc{tag}", S[S.model == m].auc.mean())
# Holm correction over the six SCOPE-vs-fine-tuned-network comparisons
H = S[S.model.isin(["cnn_ida", "cnn_resnet50"])].sort_values("p_vs_ref").reset_index(drop=True)
_adj, _run = [], 0.0
for i, p in enumerate(H.p_vs_ref):
    _run = max(_run, min(1.0, (len(H) - i) * p)); _adj.append(_run)
H["p_holm"] = _adj
num("nSigHolm", str(int((H.p_holm < 0.05).sum()))); num("nCnnTests", str(len(H)))
_pm = S[S.model.isin(["cnn_ida", "cnn_resnet50"])].p_vs_ref.max()
num("maxPvsCnn", fmt_p(_pm))

# ------------------------------------------------------------------ 2. LOSO on CT and Camelyon (final features)
def loso_table(blocks, fname, methods):
    L = [BS + "begin{tabular}{ll" + "c" * len(methods) + "}", BS + "toprule",
         "Dataset & Held-out source & " + " & ".join(SHORT.get(m, MNAME[m]) for m in methods) + f" {BS}{BS}", BS + "midrule"]
    for k, (dname, res) in enumerate(blocks):
        if res is None:
            continue
        for j, (src, d) in enumerate(sorted(res.items())):
            vals = [d.get(m, {}).get("auc", np.nan) for m in methods]
            best = np.nanmax(vals)
            cells = [("--" if np.isnan(v) else (f"{BS}textbf{{{v:.3f}}}" if np.isclose(v, best) else f"{v:.3f}")) for v in vals]
            L.append(f"{dname if j == 0 else ''} & {SITE.get(src, src)} & " + " & ".join(cells) + f" {BS}{BS}")
        L.append(BS + "midrule" if k < len(blocks) - 1 else "")
    L += [BS + "bottomrule", BS + "end{tabular}"]
    open(f"tables/{fname}.tex", "w").write("\n".join(x for x in L if x) + "\n")


MAIN = ["erm_bclip", "erm_dom", "erm_concat", "rw_concat", "wisce_concat", "srcnorm_concat", "scope"]
ct_roi, ct_raw = J("ct", "roi"), J("ct", "raw")
cam_st, cam_raw = J("camelyon", "stain"), J("camelyon", "raw")
_cols = ["erm_bclip", "erm_dom", "erm_concat", "wisce_concat", "srcnorm_concat", "scope"]
if ct_roi and any("scope_sel" in d for d in ct_roi.values()):
    _cols.append("scope_sel")
loso_table([("Chest CT", ct_roi), ("Histopathology", cam_st)], "loso2", _cols)
# which encoder SCOPE-S chose in each fold (read from the extension run's stored configurations)
for nm, (kind, var) in [("CtRoi", ("ct", "roi")), ("CamSt", ("camelyon", "stain")), ("CtRaw", ("ct", "raw")), ("CamRaw", ("camelyon", "raw"))]:
    q = f"results/sel_{kind}_{var}.json"
    if os.path.exists(q):
        ch = [d["_cfg"]["scope_sel"]["enc"] for d in json.load(open(q))["loso"].values() if "scope_sel" in d.get("_cfg", {})]
        ENCN = {"bclip": "BiomedCLIP", "dinov2": "DINOv2", "dom": "the domain encoder", "concat": "all three encoders"}
        num(f"selChoice{nm}", ", ".join(f"{ENCN[e]} {ch.count(e)}" for e in sorted(set(ch))))
for nm, res in [("CtRoi", ct_roi), ("CtRaw", ct_raw), ("CamSt", cam_st), ("CamRaw", cam_raw)]:
    if res is None:
        continue
    for m in ["scope", "erm_bclip", "erm_concat", "srcnorm_concat", "erm_dom", "erm_dinov2", "wisce_concat",
              "scope_bclip", "scope_noSC", "scope_valgate", "scope_v1", "scope_dom", "srcnorm_bclip", "scope_sel"]:
        v = [d[m]["auc"] for d in res.values() if m in d]
        if v:
            num(f"loso{nm}{m.replace('_', '').capitalize()}", np.mean(v))
            num(f"loso{nm}{m.replace('_', '').capitalize()}Bacc", np.mean([d[m]["bacc"] for d in res.values() if m in d]))
    num(f"loso{nm}Wins", str(sum(d["scope"]["auc"] >= max(d[m]["auc"] for m in MAIN if m != "scope" and m in d) - 1e-9
                                 for d in res.values())))
    num(f"loso{nm}N", str(len(res)))

# ------------------------------------------------------------------ 3. ablation (mean AUC over held-out sources)
ABL = ["scope", "scope_sel", "scope_valgate", "scope_nogate", "scope_noSC", "scope_v1", "scope_bclip", "scope_dom", "scope_dinov2"]
cols = [("CT, Phase 1", ct_roi), ("CT, raw", ct_raw), ("Histology, Phase 1", cam_st), ("Histology, raw", cam_raw)]
L = [BS + "begin{tabular}{l" + "c" * len(cols) + "}", BS + "toprule",
     "Variant & " + " & ".join(c for c, _ in cols) + f" {BS}{BS}", BS + "midrule"]
ABLTAG = {"scope": "Scope", "scope_sel": "Sel", "scope_valgate": "Valgate", "scope_nogate": "Nogate", "scope_noSC": "NoSC", "scope_v1": "VOne",
          "scope_bclip": "Bclip", "scope_dom": "Dom", "scope_dinov2": "Dino"}
CTAG = ["CtRoi", "CtRaw", "CamSt", "CamRaw"]
for m in ABL:
    cells = []
    for (_, res), ct in zip(cols, CTAG):
        v = [d[m]["auc"] for d in (res or {}).values() if m in d]
        b = [d[m]["bacc"] for d in (res or {}).values() if m in d]
        cells.append(f"{np.mean(v):.3f} / {np.mean(b):.3f}" if v else "--")
        if v:
            num(f"abl{ABLTAG[m]}{ct}Auc", np.mean(v)); num(f"abl{ABLTAG[m]}{ct}Bacc", np.mean(b))
    L.append(f"{MNAME[m]} & " + " & ".join(cells) + f" {BS}{BS}")
L += [BS + "bottomrule", BS + "end{tabular}"]
open("tables/ablation.tex", "w").write("\n".join(L) + "\n")

# ------------------------------------------------------------------ 4. controlled confounding figure + numbers
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})
panels = [("ct", "roi", "Chest CT"), ("camelyon", "stain", "Histopathology")]
CM = [("erm_bclip", "ERM (BiomedCLIP)", "o", "-"), ("erm_concat", "ERM (all encoders)", "s", "-"),
      ("srcnorm_concat", "Source standardisation", "^", "-"), ("scope", "SCOPE", "D", "--"),
      ("scope_bclip", "SCOPE (BiomedCLIP only)", "v", ":")]
fig, axes = plt.subplots(2, 2, figsize=(7.16, 4.2), sharex=True)
for c, (kind, var, title) in enumerate(panels):
    d = CONF(kind, var)
    if d is None:
        continue
    for r, met in enumerate(["auc", "bacc"]):
        g = d.groupby(["A", "B", "C", "rho", "method"])[met].mean().reset_index()   # mean over repetitions per triple
        t = g.pivot_table(index="rho", columns="method", values=met, aggfunc="mean")
        sd = g.pivot_table(index="rho", columns="method", values=met, aggfunc="std")
        nn = g.pivot_table(index="rho", columns="method", values=met, aggfunc="count")
        half = sd * st.t.ppf(0.975, nn - 1) / np.sqrt(nn)                            # 95% CI of the mean over triples
        ax = axes[r, c]
        for k, (m, mn, mk, ls) in enumerate(CM):
            if m in t:
                ax.fill_between(t.index, t[m] - half[m], t[m] + half[m], color=CAT[min(k, 3)], alpha=0.07, lw=0, zorder=1)
                ax.plot(t.index, t[m], color=CAT[min(k, 3)], lw=2 if not m.startswith("scope") else 1.5, ls=ls, marker=mk, ms=4,
                        mec="white", mew=0.6, zorder=5 if m == "scope" else 2, label=mn)
        ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True)
        if r == 0:
            ax.set_title(title, color=INK, fontsize=8)
        if r == 1:
            ax.set_xlabel(r"Confounding strength $\rho$")
        if c == 0:
            ax.set_ylabel("AUC on unseen source" if met == "auc" else "Balanced accuracy")
        for m in ["scope", "erm_concat", "erm_bclip", "srcnorm_concat", "scope_bclip", "srcnorm_bclip", "scope_sel"]:
            for rho in [0.5, 0.9, 0.95, 1.0]:
                if m in t and rho in t.index:
                    num(f"conf{kind.capitalize()}{met.capitalize()}{m.replace('_', '').capitalize()}R{int(rho * 100)}", t.loc[rho, m])
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=5, fontsize=7, labelcolor=INK)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("figures/fig_conf2.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------------------------ 5. lab (blood tests)
lab = J("lab", "-")
if lab:
    for m in ["scope", "erm_lab", "rw_lab", "srcnorm_lab", "scope_sel"]:
        v = [d[m]["auc"] for d in lab.values() if m in d]
        if v:
            num(f"lab{m.replace('_', '').capitalize()}", np.mean(v))
    num("labN", str(len(lab)))

with open("tables/numbers.tex", "w") as f:
    for k, v in sorted(NUM.items()):
        f.write(f"{BS}newcommand{{{BS}{k}}}{{{v}}}\n")
print(json.dumps(NUM, indent=1))
