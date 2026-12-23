"""Parse iCTCF CF R5 (14,860 patients, multi-country) into a tidy table.

Row format (tab separated):
  ID \t Country_Age_Sex_Temp_Underlying_Nucleic_CT_Morbidity_Mortality \t <group> ...
Each group column: GroupName_(FullName_ABBR_Value_Range)*  -- 4 fields per analyte.
We also keep the reference range, because it is site-specific.
"""
import re, sys, json
import numpy as np, pandas as pd

NUM = re.compile(r"^[<>]?\s*(-?\d+(?:\.\d+)?)")


def parse_range(r):
    """'316-354 g/L' -> (316, 354); '<0.5 ng/ml' -> (nan, 0.5); '>60' -> (60, nan)."""
    r = r.strip()
    m = re.match(r"^(-?\d+(?:\.\d+)?)\s*-\s*(-?\d+(?:\.\d+)?)", r)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.match(r"^[<≤]\s*(-?\d+(?:\.\d+)?)", r)
    if m:
        return np.nan, float(m.group(1))
    m = re.match(r"^[>≥]\s*(-?\d+(?:\.\d+)?)", r)
    if m:
        return float(m.group(1)), np.nan
    return np.nan, np.nan


def parse_value(v):
    m = NUM.match(v.strip())
    return float(m.group(1)) if m else np.nan


def label_of(nucleic, morb):
    n, m = nucleic.lower(), morb.lower()
    if "community-acquired" in m:
        return "CAP"
    if n.startswith("positive") or "confirmed later" in n or "confirmed later" in m:
        return "COVID"
    if m == "control" and n.startswith("negative"):
        return "NonPneumoniaControl"
    if m.startswith("suspected") and n.startswith("negative"):
        return "SuspectedNeg"
    return "Other"


def parse(path):
    rows, issues = [], 0
    for line in open(path, encoding="utf8", errors="ignore"):
        f = line.rstrip("\n").split("\t")
        meta = f[1].split("_")
        if len(meta) != 9:
            issues += 1
            continue
        country, age, sex, temp, underlying, nucleic, ct, morb, mort = meta
        rec = dict(pid=f[0], country=country.replace("\xa0", " "), age=parse_value(age),
                   sex=sex, temp=parse_value(temp), nucleic=nucleic, ct=ct,
                   morbidity=morb, mortality=mort, label=label_of(nucleic, morb))
        for col in f[2:]:
            parts = col.split("_")
            body = parts[1:]
            # analytes are 4-tuples (FullName, ABBR, Value, Range+unit)
            if len(body) % 4 != 0:
                issues += 1
                continue
            for i in range(0, len(body), 4):
                _, ab, val, rng = body[i:i + 4]
                lo, hi = parse_range(rng)
                rec[f"v_{ab}"] = parse_value(val)
                rec[f"lo_{ab}"] = lo
                rec[f"hi_{ab}"] = hi
        rows.append(rec)
    df = pd.DataFrame(rows)
    return df, issues


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    df, issues = parse(src)
    df.to_parquet(out) if out.endswith(".parquet") else df.to_csv(out, index=False)
    print(json.dumps({"n": len(df), "parse_issues": issues,
                      "n_analytes": sum(c.startswith("v_") for c in df.columns)}))
