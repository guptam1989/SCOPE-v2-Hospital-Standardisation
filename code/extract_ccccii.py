"""DINOv2 features for CC-CCII (class/patient/scan/slice.jpg), <=32 evenly spaced slices per scan.
Saves the same npz schema as ct_feasibility.py, with pid strings 'CCCCII_<class>_<patient>' and src 'CCCCII'."""
import os, sys, glob, collections
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

root, out = sys.argv[1], sys.argv[2]
cmap = {"NCP": "COVID", "CP": "CAP", "Normal": "Normal"}
scans = collections.defaultdict(list)
for f in glob.glob(os.path.join(root, "**", "*.*"), recursive=True):
    if not f.lower().endswith((".jpg", ".png")):
        continue
    p = f.split(os.sep)
    ci = next((i for i, x in enumerate(p) if x in cmap), None)
    if ci is None or len(p) < ci + 4:
        continue
    scans[(cmap[p[ci]], p[ci + 1], p[ci + 2])].append(f)
print("scans", len(scans), collections.Counter(k[0] for k in scans))
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
model = AutoModel.from_pretrained("facebook/dinov2-base").cuda().eval().half()
X, cls, src, pid = [], [], [], []
with torch.no_grad():
    for (c, pat, scan), fs in sorted(scans.items()):
        fs = sorted(fs)
        if len(fs) > 32:
            fs = [fs[i] for i in np.linspace(0, len(fs) - 1, 32).astype(int)]
        ims = [Image.open(f).convert("RGB") for f in fs]
        o = model(pixel_values=proc(images=ims, return_tensors="pt")["pixel_values"].cuda().half())
        X.append(torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1).float().mean(0).cpu().numpy())
        cls.append(c); src.append("CCCCII"); pid.append(f"CCCCII_{c}_{pat}")
np.savez_compressed(out, X=np.array(X), cls=cls, src=src, pid=pid)
print("saved", len(X), "scans")
