"""End-to-end CNNs under three evaluation protocols (COVID vs non-COVID, Large COVID-19 CT slice data).
Models : resnet50 (ImageNet) and ida = SE-ResNet50 + residual multi-head self-attention + 3-FC head
         (re-implementation of the authors' earlier IDA design).
Protocols: slice  - random 80/20 split of slices (common in the literature, leaks patients)
           patient- 80/20 split by patient
           loso_X - train on all sources except X, test on X (X has both classes)
usage: cnn_shortcut.py <image_root> <out.csv> <seed>
"""
import os, sys, glob, time
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
sys.path.insert(0, os.path.dirname(__file__))
from deconf import ct_source
from harmonise import ct_roi
ROI = os.environ.get("ROI", "0") == "1"          # SCOPE phase 1 applied to the CNN input
TAG = "_roi" if ROI else ""

root, out, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
NW = int(os.environ.get("NWORK", "4"))
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
cmap = {"1NonCOVID": 0, "2COVID": 1, "3CAP": 0}
files = sorted(f for f in glob.glob(os.path.join(root, "**", "*.png"), recursive=True) if "curated_data" in f)
rec = []
for f in files:
    c = next((cmap[p] for p in f.split(os.sep) if p in cmap), None)
    if c is None:
        continue
    src, pid = ct_source("?_" + os.path.splitext(os.path.basename(f))[0])
    rec.append((f, c, src, pid))
df = pd.DataFrame(rec, columns=["f", "y", "src", "pid"])
print(df.groupby(["src", "y"]).pid.nunique().unstack(fill_value=0), flush=True)

tf_tr = T.Compose([T.Resize((224, 224)), T.RandomHorizontalFlip(), T.RandomRotation(10), T.ToTensor(),
                   T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
tf_te = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])


class DS(Dataset):
    def __init__(s, d, tf): s.d, s.tf = d.reset_index(drop=True), tf
    def __len__(s): return len(s.d)
    def __getitem__(s, i):
        im = Image.open(s.d.f[i])
        return s.tf(ct_roi(im) if ROI else im.convert("RGB")), s.d.y[i]


class IDA(nn.Module):
    def __init__(s):
        super().__init__()
        s.body = timm.create_model("seresnet50", pretrained=True, num_classes=0, global_pool="")
        s.proj = nn.Conv2d(2048, 256, 1)
        s.attn = nn.MultiheadAttention(256, 4, batch_first=True)
        s.head = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.4), nn.Linear(512, 128), nn.ReLU(),
                               nn.Dropout(0.3), nn.Linear(128, 2))
    def forward(s, x):
        h = s.proj(s.body(x)).flatten(2).transpose(1, 2)     # B x HW x 256
        h = h + s.attn(h, h, h)[0]                              # residual self-attention
        return s.head(h.mean(1))


def make(name):
    return IDA() if name == "ida" else timm.create_model("resnet50", pretrained=True, num_classes=2)


def run(name, tr, te, epochs=6):
    torch.manual_seed(seed); np.random.seed(seed)
    m = make(name).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    w = torch.tensor(len(tr) / (2 * np.bincount(tr.y, minlength=2) + 1e-9), dtype=torch.float32).cuda()
    dl = DataLoader(DS(tr, tf_tr), 64, shuffle=True, num_workers=NW, worker_init_fn=lambda _: torch.set_num_threads(1), drop_last=True)
    scaler = torch.amp.GradScaler()
    for ep in range(epochs):
        m.train()
        for x, y in dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(m(x.cuda()), y.cuda(), weight=w)
            opt.zero_grad(); loss.backward(); opt.step()
        sch.step()
    m.eval(); P = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for x, _ in DataLoader(DS(te, tf_te), 128, num_workers=NW, worker_init_fn=lambda _: torch.set_num_threads(1)):
            P.append(torch.softmax(m(x.cuda()).float(), 1)[:, 1].cpu().numpy())
    p = np.concatenate(P)
    te = te.assign(p=p)
    pat = te.groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
    pat.to_csv(os.path.join(os.path.dirname(out), f"preds/cnn{TAG}_{name}_{CUR}_s{seed}.csv"))
    r = dict(n_slices=len(te), n_patients=len(pat),
             slice_acc=float(((p > .5) == te.y).mean()),
             slice_auc=float(roc_auc_score(te.y, p)) if te.y.nunique() > 1 else np.nan,
             patient_bacc=float(balanced_accuracy_score(pat.y, pat.p > .5)),
             patient_auc=float(roc_auc_score(pat.y, pat.p)) if pat.y.nunique() > 1 else np.nan)
    return r


rng = np.random.default_rng(seed)
splits = {}
idx = rng.permutation(len(df)); cut = int(.8 * len(df))
splits["slice"] = (df.iloc[idx[:cut]], df.iloc[idx[cut:]])
pids = df.pid.unique(); rng.shuffle(pids); trp = set(pids[:int(.8 * len(pids))])
splits["patient"] = (df[df.pid.isin(trp)], df[~df.pid.isin(trp)])
for s_ in ["Morozov", "Rahimzadeh", "SPGC"]:
    splits[f"loso_{s_}"] = (df[df.src != s_], df[df.src == s_])
PROTOS = os.environ.get("PROTOS", "").split(",") if os.environ.get("PROTOS") else list(splits)
rows = []
for name in os.environ.get("MODELS", "ida,resnet50").split(","):
    for k, (tr, te) in [(k, v) for k, v in splits.items() if k in PROTOS]:
        CUR = k
        t = time.time(); r = run(name, tr, te)
        rows.append(dict(model=name, protocol=k, seed=seed, minutes=round((time.time() - t) / 60, 1), **r))
        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out, index=False)
