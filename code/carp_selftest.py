"""Synthetic check: disease only at A, controls only at B, a small bridge site D, test site C (15% prevalence)."""
import numpy as np, warnings, os, sys
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import carp
from deconf import score
for seed in range(3):
    rng = np.random.default_rng(seed); d = 50
    core = rng.normal(size=d); core /= np.linalg.norm(core)
    def site(n_pos, n_neg, shift):
        y = np.array(["COVID"] * n_pos + ["Normal"] * n_neg)
        return rng.normal(size=(len(y), d)) + np.outer((y == "COVID") * 1.5, core) + shift, y
    sh = {k: rng.normal(scale=2, size=d) for k in "ABDC"}
    parts = [site(200, 0, sh["A"]), site(0, 200, sh["B"]), site(10, 10, sh["D"]), site(30, 170, sh["C"])]
    X = np.vstack([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts])
    s = np.concatenate([[k] * len(p[1]) for k, p in zip("ABDC", parts)])
    tr, te, cl = s != "C", s == "C", ["COVID", "Normal"]
    for mode in ["erm", "srcnorm", "carp"]:
        for em in [False, True]:
            P = carp.ensemble({"x": X}, ["x"], tr, te, y, s, cl, mode=mode, em=em)
            print(seed, mode, "opr" if em else "   ", {k: round(v, 3) for k, v in score(y[te], P, cl).items()})
