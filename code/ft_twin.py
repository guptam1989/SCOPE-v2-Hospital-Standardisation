"""Counterfactual site twins (CST): LoRA adaptation of a medical foundation encoder in which every training image
is paired with a twin rendered in the acquisition style of another training hospital.

Style model: the hospital-specific appearance of an image (scanner contrast, reconstruction kernel, stain colour)
sits mainly in the low-frequency Fourier amplitude, while anatomy and lesions sit in the phase. A twin keeps the
phase of the image and takes the low-frequency amplitude of a random image from another training hospital.
Because the style is borrowed from any image of that hospital, a hospital that holds a single class still
contributes its style to the other class, which is what breaks complete site-label confounding.

Training: linear probe on the frozen encoder (LP), then LoRA fine-tuning (FT) with
  L = CE(x) + CE(twin) + lambda * symmetric KL(p(x), p(twin)),   site x class balanced sample weights.
No validation set, no early stopping: a fixed schedule, so nothing is tuned on the test hospital.

usage: ft_twin.py <ct_root> <protocol> <method> <seed> <out_dir>
  protocol: loso_<Hospital> | conf_<A>_<B>_<C>_<rho>   (conf: COVID from A, Normal from B with prob. rho)
  method  : probe | erm | twinaug | cst
"""
import glob, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as Fn
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from deconf import ct_source
from harmonise import ct_roi

root, proto, method, seed, outdir = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
dev = "cuda"
torch.manual_seed(seed); np.random.seed(seed)
SL_TR, SL_TE = 16, 32                      # slices per patient per epoch (train) and at test
EP_LP, EP_FT, BS = 2, 6, 64
LAM, BETA = 1.0, 0.06                      # consistency weight, low-frequency window (fraction of image side)
MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)


# ---------------------------------------------------------------- data (phase 1 ROI, cached as uint8 224x224)
def _prep(f):
    return np.asarray(ct_roi(Image.open(f)).convert("L").resize((224, 224), Image.BICUBIC), dtype=np.uint8)


def load(cache):
    if os.path.exists(cache):
        d = np.load(cache, allow_pickle=True)
        return d["img"], d["y"], d["src"], d["pid"], d["cls"]
    cmap = {"1NonCOVID": "Normal", "2COVID": "COVID", "3CAP": "CAP"}
    files = sorted(f for f in glob.glob(os.path.join(root, "**", "*.png"), recursive=True) if "curated_data" in f)
    rec = []
    for f in files:
        c = next((cmap[p] for p in f.split(os.sep) if p in cmap), None)
        if c is not None:
            src, pid = ct_source("?_" + os.path.splitext(os.path.basename(f))[0])
            rec.append((f, c, src, pid))
    df = pd.DataFrame(rec, columns=["f", "cls", "src", "pid"])
    with Pool(int(os.environ.get("NWORK", "4"))) as p:
        img = np.stack(p.map(_prep, df.f.tolist(), chunksize=64))
    y = (df.cls == "COVID").values.astype(np.int64)
    np.savez(cache, img=img, y=y, src=df.src.values, pid=df.pid.values, cls=df.cls.values)
    return img, y, df.src.values, df.pid.values, df.cls.values


# ---------------------------------------------------------------- model: BiomedCLIP ViT-B/16 + LoRA
class LoRA(nn.Module):
    def __init__(s, base, r=8, alpha=16):
        super().__init__()
        s.base, s.scale = base, alpha / r
        s.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        s.B = nn.Parameter(torch.zeros(base.out_features, r))

    def forward(s, x):
        return s.base(x) + (x @ s.A.t() @ s.B.t()) * s.scale


def build():
    import open_clip
    m, _, _ = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    enc = m.visual
    for p in enc.parameters():
        p.requires_grad = False
    for blk in enc.trunk.blocks:
        blk.attn.qkv = LoRA(blk.attn.qkv)
        blk.attn.proj = LoRA(blk.attn.proj)
    return enc.to(dev), nn.Linear(512, 2).to(dev)


def to_input(u8):
    x = u8.float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - MEAN) / STD


# ---------------------------------------------------------------- Fourier style twins
def twin(x, style, beta=BETA):
    """x, style: B x H x W in [0,1]. Low-frequency amplitude of x replaced by a mix with that of style."""
    fx, fs = torch.fft.fft2(x), torch.fft.fft2(style)
    ax, px = torch.fft.fftshift(fx.abs(), dim=(-2, -1)), fx.angle()
    as_ = torch.fft.fftshift(fs.abs(), dim=(-2, -1))
    h, w = x.shape[-2:]; b = max(1, int(min(h, w) * beta)); ch, cw = h // 2, w // 2
    lam = torch.empty(x.shape[0], 1, 1, device=x.device).uniform_(0.5, 1.0)
    win = (slice(None), slice(ch - b, ch + b), slice(cw - b, cw + b))
    ax[win] = lam * as_[win] + (1 - lam) * ax[win]
    out = torch.fft.ifft2(torch.polar(torch.fft.ifftshift(ax, dim=(-2, -1)), px)).real
    return out.clamp(0, 1)


# ---------------------------------------------------------------- protocol
img, y, src, pid, cls = load(os.environ.get("CT_CACHE", os.path.join(root, "ct_roi224.npz")))
pat = pd.DataFrame({"pid": pid, "src": src, "y": y, "cls": cls}).groupby("pid").first()
rng = np.random.default_rng(seed)
if proto.startswith("loso_"):
    H = proto[5:]
    te_p = pat.index[pat.src == H]
    tr_p = pat.index[(pat.src != H) & pat.src.isin(["Morozov", "Rahimzadeh", "SPGC", "Bjorke", "Cohen", "Jun", "Zhao"])]
else:
    _, A, B, Cs, rho = proto.split("_"); rho = float(rho)
    pn = pat[pat.cls.isin(["COVID", "Normal"])]
    tr_p = []
    for c, home, away in (("COVID", A, B), ("Normal", B, A)):
        ih = pn.index[(pn.src == home) & (pn.cls == c)].values; ia = pn.index[(pn.src == away) & (pn.cls == c)].values
        n = min(len(ih), len(ia), 200); nh = int(round(rho * n))
        tr_p += list(rng.choice(ih, nh, replace=False)) + list(rng.choice(ia, n - nh, replace=False))
    tr_p = pd.Index(tr_p)
    te_p = pn.index[pn.src == Cs]
print(proto, method, seed, "train patients", len(tr_p), "test patients", len(te_p), flush=True)
print(pat.loc[tr_p].groupby(["src", "cls"]).size().to_string(), flush=True)

slices = pd.Series(np.arange(len(pid))).groupby(pid).apply(list)


def sample(pids, k, r):
    out = []
    for p in pids:
        s = slices[p]
        out += list(r.choice(s, min(k, len(s)), replace=False))
    return np.array(out)


ptr = pat.loc[tr_p]
cellw = ptr.groupby(["src", "y"]).size()
wpat = (1.0 / cellw.loc[list(zip(ptr.src, ptr.y))].values); wpat = wpat * len(wpat) / wpat.sum()
wmap = dict(zip(tr_p, wpat))
gimg = torch.from_numpy(img)                                  # CPU uint8
tr_src = ptr.src.values; hosp = sorted(set(tr_src))
bank = {h: gimg[sample(ptr.index[ptr.src == h], 4, rng)[:256]].to(dev) for h in hosp}
hidx = {h: i for i, h in enumerate(hosp)}

enc, head = build()


def forward(xu8, train=True):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return head(enc(to_input(xu8)).float())


def embed_feats(idx):
    enc.eval(); F = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 256):
            F.append(enc(to_input(gimg[idx[i:i + 256]].to(dev))).float().cpu())
    return torch.cat(F).numpy()


def run_epoch(opt, ft):
    idx = sample(tr_p, SL_TR, rng); rng.shuffle(idx)
    enc.train(ft)
    tot = 0.0
    for i in range(0, len(idx), BS):
        b = idx[i:i + BS]
        xb = gimg[b].to(dev); yb = torch.from_numpy(y[b]).to(dev)
        wb = torch.tensor([wmap[pid[j]] for j in b], device=dev, dtype=torch.float32)
        logits = forward(xb)
        loss = (Fn.cross_entropy(logits, yb, reduction="none") * wb).mean()
        if method in ("twinaug", "cst"):
            # style from a random image of a different training hospital
            sb = []
            for j in b:
                others = [h for h in hosp if h != src[j]] or hosp
                h = others[rng.integers(len(others))]
                sb.append(bank[h][rng.integers(len(bank[h]))])
            xt = (twin(xb.float() / 255, torch.stack(sb).float() / 255) * 255).to(torch.uint8)
            lt = forward(xt)
            loss = loss + (Fn.cross_entropy(lt, yb, reduction="none") * wb).mean()
            if method == "cst":
                p, q = Fn.log_softmax(logits.float(), 1), Fn.log_softmax(lt.float(), 1)
                kl = 0.5 * (Fn.kl_div(q, p, log_target=True, reduction="none").sum(1)
                            + Fn.kl_div(p, q, log_target=True, reduction="none").sum(1))
                loss = loss + LAM * (kl * wb).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        tot += float(loss) * len(b)
    return tot / len(idx)


t0 = time.time()
opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
for e in range(EP_LP):                                   # LP: head only
    print("LP", e, round(run_epoch(opt, ft=False), 4), flush=True)
if method != "probe":
    lora = [p for n, p in enc.named_parameters() if n.endswith(".A") or n.endswith(".B")]
    for p in lora:
        p.requires_grad = True
    opt = torch.optim.AdamW([{"params": lora, "lr": 1e-4}, {"params": head.parameters(), "lr": 1e-5}], weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EP_FT)
    for e in range(EP_FT):
        print("FT", e, round(run_epoch(opt, ft=True), 4), round(time.time() - t0), "s", flush=True)
        sch.step()

# ---------------------------------------------------------------- evaluation (patient level) + saved embeddings
te_idx = sample(te_p, SL_TE, np.random.default_rng(0)); tr_idx = sample(tr_p, SL_TE, np.random.default_rng(0))
Fte, Ftr = embed_feats(te_idx), embed_feats(tr_idx)
with torch.no_grad():
    Pte = torch.softmax(head(torch.from_numpy(Fte).to(dev)), 1)[:, 1].cpu().numpy()


def by_patient(Fx, idx):
    g = pd.DataFrame(Fx).groupby(pid[idx]).mean()
    return g.values, g.index.values


pte = pd.Series(Pte).groupby(pid[te_idx]).mean()
yte = pat.loc[pte.index, "y"].values
auc, bacc = roc_auc_score(yte, pte.values), balanced_accuracy_score(yte, pte.values > 0.5)
os.makedirs(outdir, exist_ok=True)
tag = f"{proto}_{method}_s{seed}"
Xte, Ite = by_patient(Fte, te_idx); Xtr, Itr = by_patient(Ftr, tr_idx)
np.savez_compressed(f"{outdir}/{tag}.npz", p=pte.values, y=yte, pid=pte.index.values, Xte=Xte, pte_ids=Ite,
                    Xtr=Xtr, ytr=pat.loc[Itr, "y"].values, str=pat.loc[Itr, "src"].values)
res = dict(proto=proto, method=method, seed=seed, auc=float(auc), bacc=float(bacc), n=len(yte),
           sec=round(time.time() - t0))
json.dump(res, open(f"{outdir}/{tag}.json", "w"))
print("RESULT", json.dumps(res), flush=True)
