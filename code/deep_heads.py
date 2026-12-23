"""Deep domain-generalisation baselines on frozen features, same protocols as deconf.py.
Methods: mlp (ERM), groupdro (groups = source x class), dann (gradient-reversal source adversary),
cdann (class-conditional adversary), wisce_mlp (WISCE projection + re-weighted MLP).
usage: deep_heads.py ct|lab <features> <out.csv> [seeds]
"""
import sys, itertools
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from deconf import load_ct, load_lab, source_directions, cell_weights, score

dev = "cuda" if torch.cuda.is_available() else "cpu"


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l):
        ctx.l = l; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.l * g, None


def train_head(method, Z, y, s, seed, epochs=200, lam=0.3):
    torch.manual_seed(seed); np.random.seed(seed)
    cls, srcs = sorted(set(y)), sorted(set(s))
    yi = torch.tensor([cls.index(v) for v in y], device=dev)
    si = torch.tensor([srcs.index(v) for v in s], device=dev)
    X = torch.tensor(Z, dtype=torch.float32, device=dev)
    d = Z.shape[1]
    enc = nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2)).to(dev)
    head = nn.Linear(256, len(cls)).to(dev)
    adv = nn.Sequential(nn.Linear(256 + (len(cls) if method == "cdann" else 0), 128), nn.ReLU(),
                        nn.Linear(128, len(srcs))).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()) + list(adv.parameters()),
                            lr=1e-3, weight_decay=1e-2)
    w = torch.tensor(cell_weights(y, s) if method == "wisce_mlp" else np.ones(len(y)), dtype=torch.float32, device=dev)
    g = yi * len(srcs) + si
    q = torch.ones(int(g.max()) + 1, device=dev) / (int(g.max()) + 1)
    for ep in range(epochs):
        perm = torch.randperm(len(y), device=dev)
        for b in perm.split(128):
            h = enc(X[b]); l = nn.functional.cross_entropy(head(h), yi[b], reduction="none")
            if method == "groupdro":
                gl = torch.zeros_like(q).index_add_(0, g[b], l) / torch.zeros_like(q).index_add_(0, g[b], torch.ones_like(l)).clamp(min=1)
                q = q * torch.exp(0.01 * gl.detach()); q = q / q.sum()
                loss = (q * gl).sum()
            else:
                loss = (w[b] * l).sum() / w[b].sum()
            if method in ("dann", "cdann") and len(srcs) > 1:
                ha = GRL.apply(h, lam * min(1.0, ep / 50))
                if method == "cdann":
                    ha = torch.cat([ha, nn.functional.one_hot(yi[b], len(cls)).float()], 1)
                loss = loss + nn.functional.cross_entropy(adv(ha), si[b])
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); head.eval()
    return lambda Zt: torch.softmax(head(enc(torch.tensor(Zt, dtype=torch.float32, device=dev))), 1).detach().cpu().numpy(), cls


METHODS = ["mlp", "groupdro", "dann", "cdann", "wisce_mlp"]


def fit_predict(method, Xtr, ytr, str_, Xte, classes, seed):
    sc = StandardScaler().fit(Xtr); Ztr, Zte = sc.transform(Xtr), sc.transform(Xte)
    if method == "wisce_mlp":
        U = source_directions(Ztr, ytr, str_, within_class=True)
        Ztr, Zte = Ztr - Ztr @ U @ U.T, Zte - Zte @ U @ U.T
    f, cls = train_head(method, Ztr, ytr, str_, seed)
    P = np.zeros((len(Xte), len(classes)))
    P[:, [classes.index(c) for c in cls]] = f(Zte)
    return P


if __name__ == "__main__":
    kind, path, out = sys.argv[1:4]
    seeds = range(int(sys.argv[4]) if len(sys.argv) > 4 else 3)
    X, y, s = load_ct(path) if kind == "ct" else load_lab(path, harm=True)
    classes = sorted(set(y)); rows = []
    # natural leave-one-source-out
    for v in np.unique(s):
        te = s == v
        if len(set(y[te])) < 2 or te.sum() < 20:
            continue
        tr = ~te & np.isin(y, list(set(y[te])))
        for m, sd in itertools.product(METHODS, seeds):
            rows.append(dict(protocol="loso", C=v, method=m, seed=sd, **score(y[te], fit_predict(m, X[tr], y[tr], s[tr], X[te], classes, sd), classes)))
    # controlled confounding (COVID vs Normal), same sampler as deconf.confounded
    pos, neg = "COVID", "Normal"
    both = [v for v in np.unique(s) if ((s == v) & (y == pos)).sum() >= 15 and ((s == v) & (y == neg)).sum() >= 15]
    for A, B, C in itertools.permutations(both, 3):
        for rho in (0.5, 0.9, 0.95):
            for sd in seeds:
                rng = np.random.default_rng(1000 * sd + int(rho * 100)); tr = []
                for c, home, away in ((pos, A, B), (neg, B, A)):
                    ih, ia = np.where((s == home) & (y == c))[0], np.where((s == away) & (y == c))[0]
                    n = min(len(ih), len(ia), 200); nh = int(round(rho * n))
                    tr += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
                tr = np.array(tr); te = np.where((s == C) & np.isin(y, [pos, neg]))[0]
                for m in METHODS:
                    rows.append(dict(protocol="conf", A=A, B=B, C=C, rho=rho, method=m, seed=sd,
                                     **score(y[te], fit_predict(m, X[tr], y[tr], s[tr], X[te], classes, sd), classes)))
        print("done triplet", A, B, C, flush=True)
    df = pd.DataFrame(rows); df.to_csv(out, index=False)
    print(df[df.protocol == "loso"].pivot_table(index="C", columns="method", values=["auc", "bacc"]).round(3))
    print(df[df.protocol == "conf"].pivot_table(index="rho", columns="method", values=["auc", "bacc"]).round(3))
