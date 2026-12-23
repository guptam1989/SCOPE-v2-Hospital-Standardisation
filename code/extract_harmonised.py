"""SCOPE phase 1 (label-free input harmonisation) + phase 2 embeddings (DINOv2-base and BiomedCLIP).

CT  ('roi')  : body mask (Otsu threshold, largest component, holes filled), everything outside the body set
               to zero (removes text, rulers, table, borders), crop to the body box, percentile intensity
               normalisation inside the mask, pad to square.
Histo ('stain'): Reinhard colour normalisation to fixed reference statistics (computed once from the
               first 200 sampled patches of hospital 0, no labels used).

usage:
  extract_harmonised.py largect <root> roi
  extract_harmonised.py ccccii  <root> roi
  extract_harmonised.py camelyon - raw,stain   (streams from the Hugging Face hub, nothing stored but features)
writes features/<dataset>_<variant>_{dinov2,bclip}.npz  (X, cls, src, pid; full ids, rows aligned)
"""
import os, sys, glob, collections
import numpy as np, torch
from PIL import Image

dataset, root, variants = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
dev = "cuda"

# ------------------------------------------------------------------ encoders
ENCSET = os.environ.get("ENCSET", "v1")
if ENCSET == "v1":
    import open_clip
    from transformers import AutoImageProcessor, AutoModel
    bc, _, bc_pre = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
    bc = bc.to(dev).eval().half()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")
    dm = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval().half()
    # domain-specific third encoder: radiology (RAD-DINO) for CT, pathology (Phikon) for histology
    DOM = "owkin/phikon" if dataset == "camelyon" else "microsoft/rad-dino"
    xp = AutoImageProcessor.from_pretrained(DOM)
    xm = AutoModel.from_pretrained(DOM).to(dev).eval().half()
    ENCS = ["dinov2", "bclip", "dom"]

    @torch.no_grad()
    def embed(imgs):
        a = bc.encode_image(torch.stack([bc_pre(i) for i in imgs]).to(dev).half()).float().cpu().numpy()
        o = dm(pixel_values=dp(images=imgs, return_tensors="pt")["pixel_values"].to(dev).half())
        b = torch.cat([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], 1).float().cpu().numpy()
        h = xm(pixel_values=xp(images=imgs, return_tensors="pt")["pixel_values"].to(dev).half()).last_hidden_state
        c = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy()
        return {"bclip": a, "dinov2": b, "dom": c}
else:
    # v2 encoders (2024-2025): MedSigLIP for every modality; UNI2-h and Phikon-v2 for histopathology
    from transformers import AutoImageProcessor, AutoModel, AutoProcessor
    sp = AutoImageProcessor.from_pretrained("google/medsiglip-448")
    sm = AutoModel.from_pretrained("google/medsiglip-448").to(dev).eval().half()
    ENCS = ["medsiglip"]
    if dataset == "camelyon":
        import timm
        uni = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24,
                                num_heads=24, init_values=1e-5, embed_dim=1536, mlp_ratio=2.66667 * 2, num_classes=0,
                                no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU,
                                reg_tokens=8, dynamic_img_size=True).to(dev).eval().half()
        uni_tf = timm.data.create_transform(**timm.data.resolve_data_config(uni.pretrained_cfg, model=uni))
        pp = AutoImageProcessor.from_pretrained("owkin/phikon-v2")
        pm = AutoModel.from_pretrained("owkin/phikon-v2").to(dev).eval().half()
        ENCS += ["uni2", "phikon2"]
    if dataset == "cxr":                       # PREREG_cxr.md: MedSigLIP-448 and BiomedCLIP
        import open_clip
        bc, _, bc_pre = open_clip.create_model_and_transforms("hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224")
        bc = bc.to(dev).eval().half()
        ENCS += ["bclip"]

    @torch.no_grad()
    def embed(imgs):
        px = sp(images=imgs, return_tensors="pt")["pixel_values"].to(dev).half()
        out = {"medsiglip": sm.get_image_features(pixel_values=px).float().cpu().numpy()}
        if dataset == "camelyon":
            out["uni2"] = uni(torch.stack([uni_tf(i) for i in imgs]).to(dev).half()).float().cpu().numpy()
            h = pm(pixel_values=pp(images=imgs, return_tensors="pt")["pixel_values"].to(dev).half()).last_hidden_state
            out["phikon2"] = h[:, 0].float().cpu().numpy()
        if dataset == "cxr":
            out["bclip"] = bc.encode_image(torch.stack([bc_pre(i) for i in imgs]).to(dev).half()).float().cpu().numpy()
        return out


# ------------------------------------------------------------------ phase 1 transforms
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harmonise import ct_roi, rgb2lab, reinhard as _reinhard
REF = None


def reinhard(img):
    return _reinhard(img, REF)


# ------------------------------------------------------------------ datasets
def save(name, feats, cls, src, pid):
    for enc in ENCS:
        np.savez_compressed(f"features/{name}_{enc}.npz", X=np.concatenate(feats[enc]).astype(np.float32),
                            cls=np.array(cls), src=np.array(src), pid=np.array(pid))
    print("saved", name, len(cls), flush=True)


if dataset == "largect":
    cmap = {"1NonCOVID": "Normal", "2COVID": "COVID", "3CAP": "CAP"}
    files = sorted(f for f in glob.glob(os.path.join(root, "**", "*.png"), recursive=True) if "curated_data" in f)
    recs = [(f, next(cmap[p] for p in f.split(os.sep) if p in cmap)) for f in files if any(p in cmap for p in f.split(os.sep))]
    for var in variants:
        feats, cls, pid = collections.defaultdict(list), [], []
        for i in range(0, len(recs), 128):
            b = recs[i:i + 128]
            imgs = [ct_roi(Image.open(f)) if var == "roi" else Image.open(f).convert("RGB") for f, _ in b]
            for k, v in embed(imgs).items():
                feats[k].append(v)
            for f, c in b:
                cls.append(c); pid.append("?_" + os.path.splitext(os.path.basename(f))[0])
        save(f"largect_{var}", feats, cls, ["?"] * len(cls), pid)
        if var == "roi":   # a few examples for the methodology figure
            os.makedirs("figures/roi_examples", exist_ok=True)
            for j in np.linspace(0, len(recs) - 1, 8).astype(int):
                f = recs[j][0]; b = os.path.splitext(os.path.basename(f))[0]
                Image.open(f).convert("RGB").save(f"figures/roi_examples/{b}_raw.png")
                ct_roi(Image.open(f)).save(f"figures/roi_examples/{b}_roi.png")

elif dataset == "ccccii":
    cmap = {"NCP": "COVID", "CP": "CAP", "Normal": "Normal"}
    scans = collections.defaultdict(list)
    for f in [g for g in glob.glob(os.path.join(root, "**", "*.*"), recursive=True) if g.lower().endswith((".jpg", ".png"))]:
        p = f.split(os.sep); ci = next((i for i, x in enumerate(p) if x in cmap), None)
        if ci is not None and len(p) >= ci + 4:
            scans[(cmap[p[ci]], p[ci + 1], p[ci + 2])].append(f)
    for var in variants:
        feats, cls, pid = collections.defaultdict(list), [], []
        for (c, pat, scan), fs in sorted(scans.items()):
            fs = sorted(fs); fs = [fs[i] for i in np.linspace(0, len(fs) - 1, min(32, len(fs))).astype(int)]
            imgs = [ct_roi(Image.open(f)) if var == "roi" else Image.open(f).convert("RGB") for f in fs]
            for k, v in embed(imgs).items():
                feats[k].append(v.mean(0, keepdims=True))
            cls.append(c); pid.append(f"CCCCII_{c}_{pat}")
        save(f"ccccii_{var}", feats, cls, ["CCCCII"] * len(cls), pid)

elif dataset == "camelyon":
    from datasets import load_dataset
    N = int(os.environ.get("CAM_N", "600"))          # patches per hospital x class
    repo = os.environ.get("CAM_REPO", "wltjr1007/Camelyon17-WILDS")
    pick = collections.defaultdict(list)
    per_slide = collections.Counter()
    CAP = int(os.environ.get("CAM_SLIDE_CAP", "40"))   # patches per (slide, label): forces slide diversity
    first = None
    for split in ["train", "validation", "test", "id_val", "id_test", "val"]:
        try:
            ds = load_dataset(repo, split=split, streaming=True)
        except Exception as e:
            print("skip split", split, type(e).__name__); continue
        since = 0
        for ex in ds:
            since += 1
            if since > 400000:
                break                                       # this split's hospitals are full
            if first is None:
                first = ex; print("schema:", {k: type(v).__name__ for k, v in ex.items()}, flush=True)
            ik = next(k for k, v in ex.items() if hasattr(v, "convert"))
            hk = next((k for k in ex if k.lower() in ("center", "hospital", "centre", "domain", "metadata_center")), None)
            lk = next((k for k in ex if k.lower() in ("label", "y", "tumor")), None)
            sk = "slide" if "slide" in ex else next((k for k in ex if "patient" in k.lower()), None)
            if hk is None or lk is None:
                raise SystemExit(f"cannot find hospital/label keys in {list(ex)}")
            key = (str(ex[hk]), int(ex[lk]))
            sl = str(ex[sk]) if sk else "?"
            if len(pick[key]) < N and per_slide[(sl, key)] < CAP:
                pick[key].append((ex[ik].convert("RGB"), sl)); per_slide[(sl, key)] += 1; since = 0
            if len(pick) >= 10 and all(len(v) >= N for v in pick.values()):
                break
        print("after", split, {k: len(v) for k, v in sorted(pick.items())}, flush=True)
        if len(pick) >= 10 and all(len(v) >= N for v in pick.values()):
            break
    h0 = sorted({k[0] for k in pick})[0]
    refs = [rgb2lab(np.asarray(im, dtype=np.float64)) for im, _ in (pick[(h0, 0)][:100] + pick[(h0, 1)][:100])]
    REF = (np.mean([r.mean(0) for r in refs], 0), np.mean([r.std(0) for r in refs], 0))
    recs = [(im, h, lab, sl) for (h, lab), v in sorted(pick.items()) for im, sl in v]
    for var in variants:
        feats, cls, src, pid = collections.defaultdict(list), [], [], []
        for i in range(0, len(recs), 256):
            b = recs[i:i + 256]
            imgs = [reinhard(r[0]) if var == "stain" else r[0] for r in b]
            imgs = [im.resize((224, 224), Image.BICUBIC) for im in imgs]
            for k, v in embed(imgs).items():
                feats[k].append(v)
            for _, h, lab, sl in b:
                cls.append("tumor" if lab == 1 else "normal"); src.append(f"H{h}"); pid.append(f"H{h}:{sl}")
        save(f"camelyon_{var}", feats, cls, src, pid)
        os.makedirs("figures/stain_examples", exist_ok=True)
        if var == "stain":
            for h in sorted({k[0] for k in pick}):
                im = pick[(h, 1)][0][0]; im.save(f"figures/stain_examples/H{h}_raw.png"); reinhard(im).save(f"figures/stain_examples/H{h}_stain.png")

elif dataset == "isic":
    # Fed-ISIC2019 (six centres), streamed from the hub. Task: malignant (MEL, BCC, AK, SCC) vs benign.
    # Phase 1 ('sog'): Shades-of-Gray colour constancy (Minkowski p = 6), label-free and per image.
    from datasets import load_dataset
    N = int(os.environ.get("ISIC_N", "600"))          # images per centre x class
    MAL = {0, 2, 3, 7}

    def shades_of_gray(img, p=6):
        a = np.asarray(img, dtype=np.float64)
        e = np.power(np.mean(np.power(a, p), axis=(0, 1)), 1.0 / p)
        e = e / (np.linalg.norm(e) + 1e-8) * np.sqrt(3)
        return Image.fromarray(np.clip(a / e, 0, 255).astype(np.uint8))

    pick = collections.defaultdict(list)
    for split in ["train", "test"]:
        for ex in load_dataset("flwrlabs/fed-isic2019", split=split, streaming=True):
            key = (int(ex["center"]), "malignant" if int(ex["label"]) in MAL else "benign")
            if len(pick[key]) < N:
                pick[key].append((ex["image"].convert("RGB"), int(ex["label"])))
    print({k: len(v) for k, v in sorted(pick.items())}, flush=True)
    recs = [(im, c, lab, fine) for (c, lab), v in sorted(pick.items()) for im, fine in v]
    for var in variants:
        feats, cls, src, pid = collections.defaultdict(list), [], [], []
        for i in range(0, len(recs), 128):
            b = recs[i:i + 128]
            imgs = [(shades_of_gray(r[0]) if var == "sog" else r[0]).resize((224, 224), Image.BICUBIC) for r in b]
            for k, v in embed(imgs).items():
                feats[k].append(v)
            for j, (_, c, lab, fine) in enumerate(b):
                cls.append(lab); src.append(f"C{c}"); pid.append(f"C{c}:{i + j}:{fine}")
        save(f"isic_{var}", feats, cls, src, pid)

elif dataset == "fundus":
    # Confirmatory dataset (pre-registered in PREREG_fundus.md, 2026-12-15): four DR sites, streamed.
    # Task: referable DR (ICDR grade >= 2) vs non-referable. Natural prevalence kept (<= 1000 images per site).
    # Phase 1 ('fov'): field-of-view mask, crop/pad to square, Shades-of-Gray (p = 6) inside the mask only.
    from datasets import load_dataset
    from scipy import ndimage
    NMAX = int(os.environ.get("FUNDUS_N", "1000"))
    SITES = [("APTOS", "bumbledeep/aptos", ["train"], "label_code"),
             ("Messidor2", "sngsfydy/Messidor2", ["train"], "label"),
             ("IDRiD", "amin-nejad/idrid-disease-grading", ["train", "test"], "label"),
             ("EyePACS", "bumbledeep/eyepacs", ["train"], "label_code")]

    def fov(img, p=6):
        a = np.asarray(img.convert("RGB"), dtype=np.float64)
        m = a.max(2) > 15
        lab, n = ndimage.label(m)
        if n > 1:
            m = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
        m = ndimage.binary_fill_holes(m)
        if m.sum() < 100:
            m = np.ones(a.shape[:2], bool)
        r, c = np.where(m)
        a, m = a[r.min():r.max() + 1, c.min():c.max() + 1], m[r.min():r.max() + 1, c.min():c.max() + 1]
        e = np.power(np.mean(np.power(a[m], p), axis=0), 1.0 / p)
        e = e / (np.linalg.norm(e) + 1e-8) * np.sqrt(3)
        a = np.clip(a / e, 0, 255) * m[..., None]
        h, w = m.shape; s = max(h, w)
        out = np.zeros((s, s, 3)); out[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
        return Image.fromarray(out.astype(np.uint8))

    recs = []
    for site, repo, splits, lk in SITES:
        got = []
        for split in splits:
            ds = load_dataset(repo, split=split, streaming=True).shuffle(seed=0, buffer_size=5000)
            for ex in ds:
                if len(got) >= NMAX:
                    break
                g = int(ex[lk])
                im = ex["image"].convert("RGB")
                im.thumbnail((1024, 1024))
                got.append((im, g))
        print(site, len(got), "grades", collections.Counter(g for _, g in got), flush=True)
        recs += [(im, site, g) for im, g in got]
    for var in variants:
        feats, cls, src, pid = collections.defaultdict(list), [], [], []
        for i in range(0, len(recs), 64):
            b = recs[i:i + 64]
            imgs = [(fov(r[0]) if var == "fov" else r[0]).resize((448, 448), Image.BICUBIC) for r in b]
            for k, v in embed(imgs).items():
                feats[k].append(v)
            for j, (_, site, g) in enumerate(b):
                cls.append("referable" if g >= 2 else "nonreferable"); src.append(site); pid.append(f"{site}:{i + j}:{g}")
        save(f"fundus_{var}", feats, cls, src, pid)
        if var == "fov":
            os.makedirs("figures/fundus_examples", exist_ok=True)
            for site in [s[0] for s in SITES]:
                im = next(r[0] for r in recs if r[1] == site)
                im.resize((448, 448)).save(f"figures/fundus_examples/{site}_raw.png"); fov(im).resize((448, 448)).save(f"figures/fundus_examples/{site}_fov.png")

elif dataset == "smdg":
    # Confirmatory glaucoma dataset of the revised layer (PREREG_glaucoma.md, 2026-12-16). root = unzipped archive.
    import csv, random, re
    metas = [f for f in glob.glob(os.path.join(root, "**", "*.csv"), recursive=True) if "metadata" in os.path.basename(f).lower()]
    print("metadata files:", metas, flush=True)
    meta = sorted(metas, key=lambda f: ("standard" not in f.lower(), len(f)))[0]
    rows = list(csv.DictReader(open(meta, encoding="utf-8", errors="ignore")))
    cols = list(rows[0].keys()); print("columns:", cols, flush=True)
    ncol = next(c for c in cols if c.strip().lower() in ("names", "name", "image", "filename", "file"))
    lcol = next(c for c in cols if c.strip().lower() in ("types", "type", "label", "glaucoma"))
    imgs_all = [f for f in glob.glob(os.path.join(root, "**", "*"), recursive=True)
                if f.lower().endswith((".png", ".jpg", ".jpeg")) and "full-fundus" in f.replace("\\", "/").lower()]
    bystem = {os.path.splitext(os.path.basename(f))[0]: f for f in imgs_all}
    print("full-fundus images:", len(imgs_all), flush=True)

    def source(name):
        t = [x for x in name.split("-") if not re.fullmatch(r"\d+", x) and x.lower() not in ("train", "test", "val", "validation")]
        return "-".join(t)

    by = collections.defaultdict(list)
    for r in rows:
        nm = os.path.splitext(os.path.basename(r[ncol].strip()))[0]
        try:
            lab = int(float(r[lcol]))
        except ValueError:
            continue
        if lab not in (0, 1) or nm not in bystem:
            continue
        by[source(nm)].append((bystem[nm], lab))
    print("labelled per source:", {k: collections.Counter(l for _, l in v) for k, v in sorted(by.items())}, flush=True)
    recs = []
    for site in sorted(by):
        v = sorted(by[site]); random.Random(0).shuffle(v)
        for f, lab in v[:600]:
            recs.append((f, site, lab))
    print("sampled:", collections.Counter((s, l) for _, s, l in recs), flush=True)
    for var in variants:
        feats, cls, src, pid = collections.defaultdict(list), [], [], []
        for i in range(0, len(recs), 64):
            b = recs[i:i + 64]
            ims = []
            for f, _, _ in b:
                im = Image.open(f).convert("RGB"); im.thumbnail((1024, 1024)); ims.append(im.resize((448, 448), Image.BICUBIC))
            for k, v in embed(ims).items():
                feats[k].append(v)
            for f, site, lab in b:
                cls.append("glaucoma" if lab == 1 else "normal"); src.append(site); pid.append(f"{site}:{os.path.basename(f)}")
        save(f"smdg_{var}", feats, cls, src, pid)

elif dataset == "cxr":
    # Pre-registered many-site chest radiograph set (PREREG_cxr.md). root = directory written by fetch_cxr.py,
    # images already reduced to <=1024 px and resized to 448 px (Phase 1 has no transform for this modality).
    import csv
    rows = []
    for m in sorted(glob.glob(os.path.join(root, "manifest_*.csv"))):
        rows += list(csv.DictReader(open(m)))
    rows.sort(key=lambda r: (r["site"], r["file"]))
    print("images per site/label:", collections.Counter((r["site"], r["label"]) for r in rows), flush=True)
    feats, cls, src, pid = collections.defaultdict(list), [], [], []
    for i in range(0, len(rows), 64):
        b = rows[i:i + 64]
        ims = [Image.open(os.path.join(root, r["file"])).convert("RGB") for r in b]
        for k, v in embed(ims).items():
            feats[k].append(v)
        for r in b:
            cls.append(r["label"]); src.append(r["site"]); pid.append(r["pid"])
    save("cxr_raw", feats, cls, src, pid)
