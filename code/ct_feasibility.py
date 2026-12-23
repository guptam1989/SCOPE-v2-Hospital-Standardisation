"""CT feasibility on the Large COVID-19 CT slice dataset (multi-source, COVID/CAP/normal).
1) frozen DINOv2 features per slice (GPU), 2) patient-level pooled CV vs leave-one-source-out.
Raw images live only in a temporary directory and are deleted by the job script.
"""
import os, re, sys, glob, json
import numpy as np, torch
from PIL import Image

root, out = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
files = [f for f in files if "curated_data" in f] or files  # avoid duplicated copies
cls_map = {"1NonCOVID": "Normal", "2COVID": "COVID", "3CAP": "CAP"}
recs = []
for f in files:
    parts = f.split(os.sep)
    c = next((cls_map[p] for p in parts if p in cls_map), None)
    if c is None:
        continue
    stem = os.path.splitext(os.path.basename(f))[0]
    m = re.match(r"^(\d+)_(.+)_(\d+)$", stem)  # <source>_<patient...>_<slice>
    src, pat = (m.group(1), m.group(2)) if m else ("?", stem)
    recs.append((f, c, src, f"{src}_{pat}"))
print("slices", len(recs))

if not os.path.exists(out):
    from transformers import AutoImageProcessor, AutoModel
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    model = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval().half()
    feats = []
    with torch.no_grad():
        for i in range(0, len(recs), 128):
            ims = [Image.open(r[0]).convert("RGB") for r in recs[i:i + 128]]
            x = proc(images=ims, return_tensors="pt")["pixel_values"].cuda().half()
            o = model(pixel_values=x)
            feats.append(torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1).float().cpu().numpy())
    np.savez_compressed(out, X=np.concatenate(feats), cls=[r[1] for r in recs],
                        src=[r[2] for r in recs], pid=[r[3] for r in recs])

d = np.load(out, allow_pickle=True)
X, cls, src, pid = d["X"], d["cls"], d["src"], d["pid"]
import collections
print("source x class (patients):")
tab = collections.defaultdict(collections.Counter)
for p, s, c in set(zip(pid, src, cls)):
    tab[s][c] += 1
for s in sorted(tab):
    print(" ", s, dict(tab[s]))

# patient-level aggregation (mean of slice features)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
P = sorted(set(pid)); idx = {p: i for i, p in enumerate(P)}
Xp = np.zeros((len(P), X.shape[1])); n = np.zeros(len(P))
for x, p in zip(X, pid):
    Xp[idx[p]] += x; n[idx[p]] += 1
Xp /= n[:, None]
lab = {p: c for p, c in zip(pid, cls)}; srcp = {p: s for p, s in zip(pid, src)}
C = ["COVID", "CAP", "Normal"]
y = np.array([C.index(lab[p]) for p in P]); s = np.array([srcp[p] for p in P])
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
res = {"pooled": []}
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, y):
    m = clf().fit(Xp[tr], y[tr]); pr = m.predict_proba(Xp[te])
    res["pooled"].append(roc_auc_score(y[te], pr, multi_class="ovr"))
print("pooled patient-level 5-fold macroAUC", np.round(res["pooled"], 4))
# can the model tell the SOURCE? (shortcut capacity)
ys = np.array([sorted(set(s)).index(v) for v in s])
acc = []
for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xp, ys):
    acc.append((clf().fit(Xp[tr], ys[tr]).predict(Xp[te]) == ys[te]).mean())
print("source-identification accuracy", np.round(np.mean(acc), 4), "chance", round(1 / len(set(s)), 3))
for so in sorted(set(s)):
    te = s == so
    if te.sum() < 10: continue
    m = clf().fit(Xp[~te], y[~te]); pr = m.predict_proba(Xp[te]); pres = sorted(set(y[te]))
    r = {"n": int(te.sum()), "classes": [C[i] for i in pres], "bacc": round(balanced_accuracy_score(y[te], pr.argmax(1)), 4)}
    for i in pres:
        if 0 < (y[te] == i).sum() < te.sum(): r[f"AUC_{C[i]}"] = round(roc_auc_score(y[te] == i, pr[:, i]), 4)
    res[f"LOSO_{so}"] = r; print("LOSO", so, r)
json.dump(res, open(out.replace(".npz", ".json"), "w"), indent=1, default=float)
