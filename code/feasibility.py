"""Feasibility: label x country table, missingness, leave-one-country-out baseline."""
import sys, json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv(sys.argv[1], low_memory=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)

print("=== label x country")
print(pd.crosstab(df.country, df.label, margins=True))
print("\n=== morbidity x label")
print(pd.crosstab(df.morbidity, df.label))

vcols = [c for c in df.columns if c.startswith("v_")]
miss = df[vcols].notna().groupby(df.country).mean().T
miss["overall"] = df[vcols].notna().mean()
miss = miss.sort_values("overall", ascending=False)
print("\n=== analyte availability (fraction present), top 45")
print(miss.head(45).round(2))
print("\nanalytes present in >=20% overall:", int((miss.overall >= 0.2).sum()), "of", len(vcols))

# reference-range heterogeneity across sites for common analytes
print("\n=== reference interval variety per analyte (distinct (lo,hi) pairs by country)")
for ab in [c[2:] for c in miss.index[:15]]:
    g = df.dropna(subset=[f"v_{ab}"]).groupby("country")[[f"lo_{ab}", f"hi_{ab}"]].agg(lambda s: s.round(3).mode().iloc[0] if s.notna().any() else np.nan)
    print(ab, g.to_dict("index"))

# ---- quick baseline: 3-class COVID / CAP / NonPneumoniaControl
import xgboost as xgb
d = df[df.label.isin(["COVID", "CAP", "NonPneumoniaControl"])].copy()
classes = ["COVID", "CAP", "NonPneumoniaControl"]
y = d.label.map({c: i for i, c in enumerate(classes)}).values
keep = [c for c in vcols if d[c].notna().mean() >= 0.1]
X = d[keep + ["age", "temp"]].assign(sex=(d.sex == "Male").astype(float)).values
print("\n3-class cohort:", len(d), dict(zip(classes, np.bincount(y))), "features", X.shape[1])


def fit_eval(tr, te):
    m = xgb.XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", n_jobs=4, eval_metric="mlogloss")
    m.fit(X[tr], y[tr])
    p = m.predict_proba(X[te])
    present = np.unique(y[te])
    res = {"n": int(len(te)), "classes_present": [classes[i] for i in present],
           "bacc": float(balanced_accuracy_score(y[te], p.argmax(1)))}
    if len(present) == 3:
        res["macroAUC"] = float(roc_auc_score(y[te], p, multi_class="ovr", average="macro"))
    for i in present:  # one-vs-rest AUC per class when both sides exist
        if 0 < (y[te] == i).sum() < len(te):
            res[f"AUC_{classes[i]}"] = float(roc_auc_score(y[te] == i, p[:, i]))
    return res

out = {}
cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
aucs = [fit_eval(tr, te).get("macroAUC") for tr, te in cv.split(X, y, groups=d.pid)]
out["pooled_5fold_macroAUC"] = [round(a, 4) for a in aucs if a]
print("\npooled 5-fold macro-AUC:", out["pooled_5fold_macroAUC"])
print("\n=== leave-one-country-out")
for c in d.country.value_counts().index:
    te = np.where(d.country.values == c)[0]
    tr = np.where(d.country.values != c)[0]
    if len(te) < 50:
        continue
    r = fit_eval(tr, te)
    out[c] = r
    print(c, json.dumps(r))
json.dump(out, open(sys.argv[2], "w"), indent=1)
