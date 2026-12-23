"""Post-hoc sensitivity analysis of the pre-registered glaucoma test (not registered, reported as such).

The registered site rule treats the online, offline and main partitions of OIA-ODIR as three sources.
Here they are merged into one site, so that ODIR images are never in training and test at once, and the
primary comparison (scope_rev vs erm_rev, mean leave-one-site-out AUC) is repeated with the same code.
usage (from ~/fragmm): rev_odir.py   ->  results/rev_smdg_odir.json
"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon

os.environ.setdefault("NO_TORCH", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scope_rev as R

hv, av, encs, pos, neg = R.CFG["smdg"]
F, y, s, _ = R.load("smdg", av, encs)
s = np.where(np.char.startswith(s.astype(str), "OIA-ODIR"), "OIA-ODIR-ALL", s.astype(str))
E, classes = encs.split(","), sorted(set(y))
groups = np.arange(len(y)).astype(str)
per, site = {}, {}
for v, te, tr in R.folds(y, s, R.TEST_MIN["smdg"]):
    P = {}
    for name, mode, wtd in (("erm_rev", "erm", False), ("erm_rev_w", "erm", True), ("scope_rev", "srcnorm", True)):
        P[name], _ = R.layer(F, E, tr, te, y, s, classes, mode, wtd)
    per[v] = (y[te], groups[te], P)
    site[v] = {k: R.mauc(y[te], p, classes) for k, p in P.items()}
    print(v, {k: round(x, 3) for k, x in site[v].items()}, flush=True)
out = {"sites": site, "n_sites": len(per)}
for a, b in (("scope_rev", "erm_rev"), ("scope_rev", "erm_rev_w")):
    r = R.cluster_boot(per, a, b, classes, np.random.default_rng(1))
    d = [site[v][a] - site[v][b] for v in site]
    out[f"{a}-{b}"] = dict(delta=float(r["delta"]), lo=float(r["lo"]), hi=float(r["hi"]), p=float(r["p"]),
                           wilcoxon_p=float(wilcoxon(d).pvalue), n_pos=int(sum(x > 0 for x in d)),
                           mean_a=float(np.mean([site[v][a] for v in site])), mean_b=float(np.mean([site[v][b] for v in site])))
    print(a, b, out[f"{a}-{b}"], flush=True)
json.dump(out, open("results/rev_smdg_odir.json", "w"), indent=1)
print("done", flush=True)
