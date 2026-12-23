"""Computational cost of SCOPE on the hardware used for all experiments (one MIG slice of an H100).
1. Encoder throughput: preprocessing + half-precision forward pass of the three frozen encoders on 512
   synthetic 224x224 RGB images in batches of 64 (after two warm-up batches), images per second.
2. SCOPE fitting and prediction time for one leave-one-source-out fold (CT, MosMedData held out, Phase 1
   features), single CPU thread, median of five repeats.
Fine-tuning times of the CNNs are read from the per-run logs results/cnn_shortcut_s*.csv (column minutes).
Writes results/time_cost.json and tables/numbers_cost.tex.
usage: time_cost.py   (run from ~/fragmm, GPU job)"""
import glob, json, os, sys, time
import numpy as np, pandas as pd, torch
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
BS = chr(92)
out = {}

# ---------------------------------------------------------------- 1. encoders
import open_clip
from transformers import AutoImageProcessor, AutoModel
dev = "cuda"
rng = np.random.default_rng(0)
imgs = [Image.fromarray(rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)) for _ in range(512)]
bc, _, bc_pre = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
bc = bc.to(dev).eval().half()
ENC = {"bclip": lambda b: bc.encode_image(torch.stack([bc_pre(i) for i in b]).to(dev).half())}
for name, rid in [("dinov2", "facebook/dinov2-base"), ("raddino", "microsoft/rad-dino"), ("phikon", "owkin/phikon")]:
    p = AutoImageProcessor.from_pretrained(rid); m = AutoModel.from_pretrained(rid).to(dev).eval().half()
    ENC[name] = (lambda p, m: (lambda b: m(pixel_values=p(images=b, return_tensors="pt")["pixel_values"].to(dev).half()).last_hidden_state))(p, m)
with torch.no_grad():
    for name, f in ENC.items():
        for b in range(2):
            f(imgs[:64])
        torch.cuda.synchronize(); t = time.perf_counter()
        for b in range(0, 512, 64):
            f(imgs[b:b + 64])
        torch.cuda.synchronize()
        out[f"ips_{name}"] = 512 / (time.perf_counter() - t)
        print(name, round(out[f"ips_{name}"], 1), "images/s", flush=True)
for kind, third in [("ct", "raddino"), ("camelyon", "phikon")]:
    out[f"ips_all_{kind}"] = 1 / sum(1 / out[f"ips_{e}"] for e in ["bclip", "dinov2", third])

# ---------------------------------------------------------------- 2. SCOPE fit / predict (CPU, one thread)
torch.set_num_threads(1)
from scope import load_feats, build, SCOPE
F, y, s, _ = load_feats("ct", "roi")
X = build(F, "concat"); te = s == "Morozov"; tr = ~te & np.isin(y, list(set(y[te])))
fit_t, pred_t = [], []
for _ in range(5):
    t = time.perf_counter(); m = SCOPE(lam=1.0, scale=True, C=0.05, em=False, offset="plain").fit(X[tr], y[tr], s[tr])
    fit_t.append(time.perf_counter() - t)
    t = time.perf_counter(); m.predict_proba(X[te]); pred_t.append(time.perf_counter() - t)
out.update(scope_fit_s=float(np.median(fit_t)), scope_predict_s=float(np.median(pred_t)),
           scope_n_train=int(tr.sum()), scope_n_test=int(te.sum()), scope_dim=int(X.shape[1]))
print("SCOPE fit", out["scope_fit_s"], "s; predict", out["scope_predict_s"], "s", flush=True)

# ---------------------------------------------------------------- 3. CNN fine-tuning time from the run logs
C = pd.concat([pd.read_csv(f) for f in glob.glob("results/cnn_shortcut_s*.csv")])
C = C[C.protocol.str.startswith("loso")]
for mname in ["ida", "resnet50"]:
    out[f"cnn_min_{mname}"] = float(C[C.model == mname].minutes.mean())
json.dump(out, open("results/time_cost.json", "w"), indent=1)
with open("tables/numbers_cost.tex", "w") as f:
    for k, v in out.items():
        name = "cost" + "".join(w.capitalize() for w in k.replace("_", " ").split())
        name = "".join(ch for ch in name if ch.isalpha())
        val = (f"{v:.2f}" if v < 10 else f"{v:.0f}") if isinstance(v, float) else f"{v}"
        f.write(f"{BS}newcommand{{{BS}{name}}}{{{val}}}\n")
print(json.dumps(out, indent=1))
