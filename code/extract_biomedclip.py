"""BiomedCLIP image embeddings for both CT datasets (same npz schema as the DINOv2 files).
usage: extract_biomedclip.py largect <root> <out.npz> | ccccii <root> <out.npz>"""
import os, sys, glob, collections
import numpy as np, torch
from PIL import Image
import open_clip

kind, root, out = sys.argv[1:4]
model, _, pre = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
model = model.cuda().eval().half()


def embed(files):
    x = torch.stack([pre(Image.open(f).convert("RGB")) for f in files]).cuda().half()
    with torch.no_grad():
        return model.encode_image(x).float().cpu().numpy()


X, cls, src, pid = [], [], [], []
if kind == "largect":
    cmap = {"1NonCOVID": "Normal", "2COVID": "COVID", "3CAP": "CAP"}
    files = sorted(f for f in glob.glob(os.path.join(root, "**", "*.png"), recursive=True) if "curated_data" in f)
    recs = [(f, next(cmap[p] for p in f.split(os.sep) if p in cmap)) for f in files if any(p in cmap for p in f.split(os.sep))]
    for i in range(0, len(recs), 256):
        b = recs[i:i + 256]
        X.append(embed([r[0] for r in b]))
        for f, c in b:
            stem = os.path.splitext(os.path.basename(f))[0]
            cls.append(c); src.append("?"); pid.append("?_" + stem)
    X = np.concatenate(X)
else:
    cmap = {"NCP": "COVID", "CP": "CAP", "Normal": "Normal"}
    scans = collections.defaultdict(list)
    for f in [g for g in glob.glob(os.path.join(root, "**", "*.*"), recursive=True) if g.lower().endswith((".jpg", ".png"))]:
        p = f.split(os.sep); ci = next((i for i, x in enumerate(p) if x in cmap), None)
        if ci is not None and len(p) >= ci + 4:
            scans[(cmap[p[ci]], p[ci + 1], p[ci + 2])].append(f)
    for (c, pat, scan), fs in sorted(scans.items()):
        fs = sorted(fs)
        fs = [fs[i] for i in np.linspace(0, len(fs) - 1, min(32, len(fs))).astype(int)]
        X.append(embed(fs).mean(0)); cls.append(c); src.append("CCCCII"); pid.append(f"CCCCII_{c}_{pat}")
    X = np.array(X)
np.savez_compressed(out, X=X, cls=cls, src=src, pid=pid)
print("saved", X.shape)
