"""Single-column version of the leave-one-site-out table, from results/loo_site.csv (written by loo_site.py).
Writes tables/rev_loo_col.tex. Usage: python make_loo_table.py <results dir> <tables dir>"""
import sys
import numpy as np, pandas as pd

res, tab = sys.argv[1], sys.argv[2]
D = pd.read_csv(f"{res}/loo_site.csv")
NAME = {"ct": "CT", "camelyon": "Histology", "isic": "Dermoscopy", "fundus": "Fundus", "smdg": "Glaucoma$^\\dagger$", "cxr": "Chest X-ray$^\\ddagger$"}
SITE = {"CCCCII": "CC-CCII", "Morozov": "MosMedData", "Rahimzadeh": "COVID-CTset", "Messidor2": "Messidor-2", "CRFO-v4": "CRFO-v4"}


def pc(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


with open(f"{tab}/rev_loo_col.tex", "w") as f:
    f.write("\\begin{tabular}{lccll}\n\\toprule\n")
    f.write("Data & Mean & Median & Largest gain & Mean without it ($p$) \\\\\n\\midrule\n")
    for k in NAME:
        R = D[D.data == k]
        if R.empty:
            continue
        t = R.loc[R.site_delta.idxmax()]
        f.write(f"{NAME[k]} & ${R.site_delta.mean():+.3f}$ & ${np.median(R.site_delta):+.3f}$ & "
                f"{SITE.get(t.dropped, t.dropped)} (${t.site_delta:+.3f}$) & ${t['mean']:+.3f}$ ({pc(t.p)}) \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")
print(open(f"{tab}/rev_loo_col.tex").read())
