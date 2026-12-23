"""Cross-source near-duplicate audit for the chest CT collection.
Every slice of a test hospital is compared with every slice of all other sources by the cosine similarity of
its frozen DINOv2 embedding (raw input, no harmonisation). A slice whose nearest neighbour in another source
reaches the threshold is a candidate duplicate that would leak a test image into training.
The within-patient similarity of adjacent slices is reported as a reference for what near-identical means.
Writes results/dup_audit.json and tables/numbers_dup.tex.
usage: dup_audit.py   (run from ~/fragmm)"""
import json, os, sys
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from deconf import ct_source

BS = chr(92)
TESTS = ["Morozov", "Rahimzadeh", "SPGC", "CCCCII"]
THR = [0.990, 0.995, 0.999]


def load(enc):
    d = np.load(f"features/largect_raw_{enc}.npz", allow_pickle=True)
    src, pid = zip(*[ct_source(str(p)) for p in d["pid"]])
    c = np.load(f"features/ccccii_raw_{enc}.npz", allow_pickle=True)
    X = np.vstack([d["X"], c["X"]]).astype(np.float32)
    src = np.array(list(src) + ["CCCCII"] * len(c["X"])); pid = np.array(list(pid) + [str(p) for p in c["pid"]])
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
    return X, src, pid


out = {}
for enc in ["dinov2", "bclip"]:
    X, src, pid = load(enc)
    res = {"n_slices": int(len(X)), "per_source": {}}
    for t in TESTS:
        it, io = np.where(src == t)[0], np.where(src != t)[0]
        best, arg = np.full(len(it), -1.0, np.float32), np.zeros(len(it), int)
        for a in range(0, len(it), 2048):
            S = X[it[a:a + 2048]] @ X[io].T
            j = S.argmax(1); best[a:a + 2048] = S[np.arange(len(j)), j]; arg[a:a + 2048] = io[j]
        # reference: nearest other slice of the same patient (adjacent slices are near-identical by construction)
        same = []
        for p in np.unique(pid[it])[:200]:
            ix = it[pid[it] == p]
            if len(ix) > 1:
                S = X[ix] @ X[ix].T; np.fill_diagonal(S, -1); same.append(float(np.median(S.max(1))))
        r = {"n_slices": int(len(it)), "n_patients": int(len(np.unique(pid[it]))),
             "max_cross_source_sim": float(best.max()), "median_cross_source_nn_sim": float(np.median(best)),
             "median_within_patient_nn_sim": float(np.median(same)) if same else None}
        for thr in THR:
            hit = best >= thr
            r[f"slices_ge_{thr}"] = int(hit.sum())
            r[f"patients_ge_{thr}"] = int(len(np.unique(pid[it][hit])))
            r[f"matched_sources_ge_{thr}"] = pd.Series(src[arg[hit]]).value_counts().to_dict()
        res["per_source"][t] = r
        print(enc, t, {k: v for k, v in r.items() if not k.startswith("matched")}, flush=True)
    out[enc] = res
json.dump(out, open("results/dup_audit.json", "w"), indent=1)

KEY = {"Morozov": "Mosmed", "Rahimzadeh": "Ctset", "SPGC": "Spgc", "CCCCII": "Ccccii"}
with open("tables/numbers_dup.tex", "w") as f:
    for t in TESTS:
        r = out["dinov2"]["per_source"][t]
        f.write(f"{BS}newcommand{{{BS}dupSlices{KEY[t]}}}{{{r['slices_ge_0.995']}}}\n")
        f.write(f"{BS}newcommand{{{BS}dupPatients{KEY[t]}}}{{{r['patients_ge_0.995']}}}\n")
        f.write(f"{BS}newcommand{{{BS}dupMaxSim{KEY[t]}}}{{{r['max_cross_source_sim']:.3f}}}\n")
        f.write(f"{BS}newcommand{{{BS}dupNnSim{KEY[t]}}}{{{r['median_cross_source_nn_sim']:.3f}}}\n")
        if r["median_within_patient_nn_sim"] is not None:
            f.write(f"{BS}newcommand{{{BS}dupSameSim{KEY[t]}}}{{{r['median_within_patient_nn_sim']:.3f}}}\n")
    tot = sum(out["dinov2"]["per_source"][t]["slices_ge_0.995"] for t in TESTS)
    totn = sum(out["dinov2"]["per_source"][t]["n_slices"] for t in TESTS)
    f.write(f"{BS}newcommand{{{BS}dupSlicesTotal}}{{{tot}}}\n{BS}newcommand{{{BS}dupTestSlices}}{{{totn:,}}}\n")
print("done")
