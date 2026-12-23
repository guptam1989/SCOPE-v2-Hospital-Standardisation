"""Bold the best value in the generated result tables (writes tables/<name>_bold.tex).

Run from the manuscript folder after the tables are regenerated: python ../code/bold_tables.py
Ties at the printed precision are all bolded.
"""
import re

NUM = re.compile(r"^\$?([+-]?\d+\.\d+)\$?")


def val(cell):
    m = NUM.match(cell.strip())
    return float(m.group(1)) if m else None


def bold(cell):
    c = cell.strip()
    m = re.match(r"^(\$?[+-]?\d+\.\d+\$?)(.*)$", c)
    return f"\\textbf{{{m.group(1)}}}{m.group(2)}" if m else c


def rows(lines):
    for i, l in enumerate(lines):
        if "&" in l and l.rstrip().endswith("\\\\") and not l.lstrip().startswith(("Data", "Held-out", " &", "&")):
            yield i


def best_in(cells, idx, key=max):
    vs = [(j, val(cells[j])) for j in idx]
    vs = [(j, v) for j, v in vs if v is not None]
    if len(vs) < 2:
        return cells
    b = key(v for _, v in vs)
    return [bold(c) if j in [k for k, v in vs if v == b] else c for j, c in enumerate(cells)]


def split(l):
    body = l.rstrip()[:-2]
    return [c.strip() for c in body.split("&")]


def join(cells):
    return " & ".join(cells) + " \\\\"


def per_row(name, groups):
    L = open(f"tables/{name}.tex", encoding="utf8").read().split("\n")
    for i, l in enumerate(L):
        if "&" in l and l.rstrip().endswith("\\\\") and "toprule" not in l:
            c = split(l)
            if any(val(x) is None for g in groups for x in [c[j] for j in g if j < len(c)]):
                continue
            for g in groups:
                c = best_in(c, g)
            L[i] = join(c)
    open(f"tables/{name}_bold.tex", "w", encoding="utf8", newline="\n").write("\n".join(L))


def conf(name):
    """Blocks of three methods per collection; bold best AUC and best bAcc per rho column."""
    L = open(f"tables/{name}.tex", encoding="utf8").read().split("\n")
    block = []
    def flush():
        if not block:
            return
        cells = {i: split(L[i]) for i in block}
        ncol = len(next(iter(cells.values())))
        for j in range(2, ncol):
            for part in (0, 1):
                vs = {}
                for i in block:
                    a = cells[i][j].split("/")
                    if len(a) == 2 and val(a[part]) is not None:
                        vs[i] = val(a[part])
                if len(vs) < 2:
                    continue
                b = max(vs.values())
                for i in vs:
                    if vs[i] == b:
                        a = [x.strip() for x in cells[i][j].split("/")]
                        if not a[part].startswith("\\textbf"):
                            a[part] = f"\\textbf{{{a[part]}}}"
                        cells[i][j] = " / ".join(a)
        for i in block:
            L[i] = join(cells[i])
        block.clear()
    for i, l in enumerate(L):
        if "/" in l and l.rstrip().endswith("\\\\"):
            block.append(i)
        elif "midrule" in l or "bottomrule" in l:
            flush()
    flush()
    open(f"tables/{name}_bold.tex", "w", encoding="utf8", newline="\n").write("\n".join(L))


if __name__ == "__main__":
    per_row("rev_loso", [[2, 3], [6, 7]])          # ERM vs SCOPE AUC, ERM vs SCOPE bAcc
    per_row("v2_matched", [[2, 3]])                # comparator vs SCOPE-v2
    per_row("rev_ablation", [[1, 2, 3, 4, 5]])     # best configuration per collection
    conf("rev_conf")
    # decomposition: largest change in AUC and in balanced accuracy over the variants
    L = open("tables/rev_decomp_col.tex", encoding="utf8").read().split("\n")
    R = [i for i, l in enumerate(L) if "&" in l and l.rstrip().endswith("\\\\") and not l.startswith("Variant")]
    for col in (1, 4):
        b = max(val(split(L[i])[col]) for i in R)
        for i in R:
            c = split(L[i])
            if val(c[col]) == b:
                c[col] = bold(c[col]); L[i] = join(c)
    open("tables/rev_decomp_col_bold.tex", "w", encoding="utf8", newline="\n").write("\n".join(L))
    print("ok")
