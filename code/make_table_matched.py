"""LaTeX table of the matched held-out comparison from results/stats_matched.csv.
usage: make_table_matched.py <results_dir> <out.tex>"""
import sys
import pandas as pd

BS = chr(92)  # backslash, kept out of string literals on purpose
S = pd.read_csv(f"{sys.argv[1]}/stats_matched.csv")
SITE = [("Morozov", "MosMedData"), ("Rahimzadeh", "COVID-CTset"), ("SPGC", "SPGC")]
MOD = [("cnn_ida", "IDA (fine-tuned)"), ("cnn_resnet50", "ResNet-50 (fine-tuned)"),
       ("probe_dinov2", "DINOv2 probe"), ("probe_bclip", "BiomedCLIP probe")]


def fp(p):
    if pd.isna(p):
        return "--"
    if p < 1e-3:
        m, e = f"{p:.1e}".split("e")
        return f"${m}{BS}times10^{{{int(e)}}}$"
    return f"{p:.3f}"


out = [BS + "begin{tabular}{llcc}", BS + "toprule",
       f"Held-out source & Model & AUC [95{BS}% CI] & $p$ vs IDA {BS}{BS}", BS + "midrule"]
for k, (s, sn) in enumerate(SITE):
    sub = S[S.site == s].set_index("model")
    best = sub.auc.max()
    for j, (m, mn) in enumerate(MOD):
        r = sub.loc[m]
        a = f"{r.auc:.3f}"
        a = f"{BS}textbf{{{a}}}" if r.auc == best else a
        lab = f"{sn} ($n={int(r.n)}$)" if j == 0 else ""
        out.append(f"{lab} & {mn} & {a} {r.ci} & {fp(r.delong_p_vs_ida)} {BS}{BS}")
    if k < len(SITE) - 1:
        out.append(BS + "midrule")
out += [BS + "bottomrule", BS + "end{tabular}"]
open(sys.argv[2], "w").write("\n".join(out) + "\n")
print("\n".join(out))
