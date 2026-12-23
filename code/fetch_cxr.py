"""Builds the pre-registered many-site chest radiograph sample (PREREG_cxr.md).

usage: fetch_cxr.py <meta_dir> <work_tmp> <out_dir> [site ...]
For every source: read its label metadata, apply the label rule, keep frontal views and one image per patient
where an identifier exists, shuffle with seed 0, keep at most 600 images, fetch only those images (file by file
for the large mirrors, whole archive for the small ones, deleted afterwards), reduce to <=1024 px, resize to
448 px and store as lossless PNG in <out_dir>/<site>/. Appends rows to <out_dir>/manifest.csv
(file, site, label, pid). Nothing is embedded here.
"""
import csv, glob, os, random, shutil, sys, time, zipfile
import pandas as pd
from PIL import Image
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi(); api.authenticate()
META, TMP, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
ONLY = set(sys.argv[4:])
NMAX = 600
os.makedirs(OUT, exist_ok=True)
MAN = os.path.join(OUT, f"manifest_{os.environ.get('JOBTAG', 'x')}.csv")


def log(*a):
    print(*a, flush=True)


def sample(recs):
    """recs: list of (key, label, pid). One per patient (first key after sorting), shuffle seed 0, cap 600."""
    recs = sorted(recs)
    seen, keep = set(), []
    for k, lab, pid in recs:
        if pid is not None:
            if pid in seen:
                continue
            seen.add(pid)
        keep.append((k, lab, pid))
    random.Random(0).shuffle(keep)
    return keep[:NMAX]


def get_file(slug, path, dest):
    """Fetch one file of a Kaggle dataset with back-off on rate limits. Returns the local path or None."""
    os.makedirs(dest, exist_ok=True)
    for attempt in range(8):
        try:
            api.dataset_download_file(slug, path, path=dest, quiet=True)
            base = os.path.basename(path)
            for cand in (os.path.join(dest, base), os.path.join(dest, base + ".zip")):
                if os.path.exists(cand):
                    if cand.endswith(".zip") and zipfile.is_zipfile(cand):
                        with zipfile.ZipFile(cand) as z:
                            z.extractall(dest)
                        os.remove(cand)
                        return os.path.join(dest, base)
                    return cand
            return None
        except Exception as e:
            msg = repr(e)
            if "429" in msg or "Too Many" in msg or "Connection" in msg or "Timeout" in msg:
                time.sleep(min(300, 15 * 2 ** attempt)); continue
            log("  fetch failed", path, msg[:200]); return None
    log("  fetch gave up", path); return None


def get_archive(slug, dest):
    os.makedirs(dest, exist_ok=True)
    for attempt in range(6):
        try:
            api.dataset_download_files(slug, path=dest, unzip=True, quiet=True)
            return True
        except Exception as e:
            log("  archive retry", slug, repr(e)[:200]); time.sleep(min(300, 30 * 2 ** attempt))
    return False


def store(site, items, opener):
    """items: (key, label, pid); opener(key) -> local file or None."""
    d = os.path.join(OUT, site); os.makedirs(d, exist_ok=True)
    rows, miss = [], 0
    for i, (k, lab, pid) in enumerate(items):
        f = opener(k)
        if f is None or not os.path.exists(f):
            miss += 1; continue
        try:
            im = Image.open(f); im = im.convert("L").convert("RGB") if im.mode not in ("RGB",) else im.convert("RGB")
            im.thumbnail((1024, 1024)); im = im.resize((448, 448), Image.BICUBIC)
        except Exception as e:
            log("  unreadable", k, repr(e)[:100]); miss += 1; continue
        name = f"{i:04d}.png"; im.save(os.path.join(d, name))
        rows.append((f"{site}/{name}", site, lab, f"{site}:{pid if pid is not None else k}"))
        if f.startswith(TMP) and opener.__name__ == "per_file":
            os.remove(f)
        if (i + 1) % 100 == 0:
            log(f"  {site} {i + 1}/{len(items)}")
    new = not os.path.exists(MAN)
    with open(MAN, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["file", "site", "label", "pid"])
        w.writerows(rows)
    n = pd.Series([r[2] for r in rows]).value_counts().to_dict()
    log(f"STORED {site}: {len(rows)} images {n}, missing {miss}")


def per_file_opener(slug, prefix=""):
    dest = os.path.join(TMP, slug.replace("/", "__"))

    def per_file(k):
        return get_file(slug, prefix + k, dest)
    return per_file


def find(root, pattern):
    return sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))


def first_csv(root, *words):
    c = [f for f in find(root, "*.csv") if all(w in os.path.basename(f).lower() for w in words)]
    return c[0] if c else None


# ------------------------------------------------------------------ sources
def nih():
    df = pd.read_csv(os.path.join(META, "nih-chest-xrays__data", "Data_Entry_2017.csv"))
    names = sorted(df["Image Index"])
    folder = {n: (1 if i < 4999 else 2 + (i - 4999) // 10000) for i, n in enumerate(names)}   # mirror layout
    df = df[df["View Position"].isin(["PA", "AP"])]
    recs = [(r["Image Index"], "normal" if r["Finding Labels"] == "No Finding" else "abnormal", str(r["Patient ID"])) for _, r in df.iterrows()]
    items = sample(recs)
    op = per_file_opener("nih-chest-xrays/data")

    def per_file(k):
        return op(f"images_{folder[k]:03d}/images/{k}")
    store("NIH", items, per_file)


CHEX13 = ["Enlarged Cardiomediastinum", "Cardiomegaly", "Lung Opacity", "Lung Lesion", "Edema", "Consolidation", "Pneumonia",
          "Atelectasis", "Pneumothorax", "Pleural Effusion", "Pleural Other", "Fracture"]


def chexpert():
    df = pd.read_csv(os.path.join(META, "ashery__chexpert", "train.csv"))
    df = df[df["Frontal/Lateral"] == "Frontal"]
    recs = []
    for _, r in df.iterrows():
        pos = any(r[c] == 1 for c in CHEX13 if c in r)
        if r["No Finding"] == 1 and not pos:
            lab = "normal"
        elif pos:
            lab = "abnormal"
        else:
            continue
        p = r["Path"].replace("CheXpert-v1.0-small/", "")
        recs.append((p, lab, p.split("/")[1]))
    log("CheXpert findings used:", CHEX13)
    items = sample(recs)
    op = per_file_opener("ashery/chexpert")

    def per_file(k):
        return op(k)
    store("CheXpert", items, per_file)


def indiana():
    slug = "raddar/chest-xrays-indiana-university"; d = os.path.join(META, slug.replace("/", "__"))
    for f in ("indiana_reports.csv", "indiana_projections.csv"):
        if not os.path.exists(os.path.join(d, f)):
            get_file(slug, f, d)
    rep = pd.read_csv(os.path.join(d, "indiana_reports.csv")); pro = pd.read_csv(os.path.join(d, "indiana_projections.csv"))
    log("Indiana columns", list(rep.columns), list(pro.columns))
    pro = pro[pro["projection"].astype(str).str.lower() == "frontal"].merge(rep[["uid", "Problems"]], on="uid")
    recs = [(r["filename"], "normal" if str(r["Problems"]).strip().lower() == "normal" else "abnormal", str(r["uid"])) for _, r in pro.iterrows()]
    items = sample(recs)
    op = per_file_opener(slug, "images/images_normalized/")

    def per_file(k):
        return op(k)
    store("Indiana", items, per_file)


def archive_site(slug, build):
    dest = os.path.join(TMP, slug.replace("/", "__") + "_full")
    if not get_archive(slug, dest):
        log(f"DROPPED {slug}: archive not obtainable"); return
    try:
        for site, items, opener in build(dest):
            if ONLY and site not in ONLY:
                continue
            if items is None:
                log(f"DROPPED {site}: {opener}"); continue
            store(site, items, opener)
    finally:
        shutil.rmtree(dest, ignore_errors=True)


def padchest(root):
    c = find(root, "*.csv"); log("PadChest csv", c)
    df = pd.read_csv(c[0]); log("PadChest columns", list(df.columns))
    imgs = {os.path.basename(f): f for f in find(root, "*.png")}
    proj = next((x for x in df.columns if x.lower() == "projection"), None)
    if proj:
        df = df[df[proj].astype(str).isin(["PA", "AP", "AP_horizontal"])]
    recs = []
    for _, r in df.iterrows():
        labs = [t.strip().strip("'\" ").lower() for t in str(r["Labels"]).strip("[]").split(",") if t.strip().strip("'\" ")]
        if not labs or "exclude" in labs or labs == ["nan"]:
            continue
        if r["ImageID"] not in imgs:
            continue
        recs.append((r["ImageID"], "normal" if labs == ["normal"] else "abnormal", str(r.get("PatientID"))))
    yield "PadChest", sample(recs), (lambda k: imgs.get(k))


def vindr(root):
    c = first_csv(root, "train"); log("VinDr csv", c, find(root, "*.csv"))
    df = pd.read_csv(c); log("VinDr columns", list(df.columns))
    imgs = {os.path.splitext(os.path.basename(f))[0]: f for f in find(root, "*.png") if "/train/" in f.replace("\\", "/")}
    g = df.groupby("image_id")["class_name"].apply(lambda v: all(x == "No finding" for x in v))
    recs = [(i, "normal" if nf else "abnormal", None) for i, nf in g.items() if i in imgs]
    yield "VinDr", sample(recs), (lambda k: imgs.get(k))


def siim(root):
    cs = find(root, "*.csv"); log("SIIM csv", cs)
    st = [f for f in cs if "study" in os.path.basename(f).lower()]
    if not st:
        yield "SIIM", None, "study-level label file not in the mirror"; return
    s = pd.read_csv(st[0]); log("SIIM study columns", list(s.columns))
    im = [f for f in cs if "image" in os.path.basename(f).lower()]
    img = pd.read_csv(im[0]) if im else None
    files = {os.path.splitext(os.path.basename(f))[0]: f for f in find(root, "*.jpg") if "/train/" in f.replace("\\", "/")}
    s["sid"] = s["id"].str.replace("_study", "")
    neg = next(c for c in s.columns if c.startswith("Negative"))
    lab = dict(zip(s["sid"], s[neg].map(lambda v: "normal" if v == 1 else "abnormal")))
    recs = []
    if img is not None:
        for _, r in img.iterrows():
            iid = r["id"].replace("_image", ""); sid = r["StudyInstanceUID"]
            if iid in files and sid in lab:
                recs.append((iid, lab[sid], sid))
    yield "SIIM", (sample(recs) if recs else None) or None, (lambda k: files.get(k)) if recs else "no image-study link"


def kmader(root):
    pngs = find(root, "*.png")
    for site, tag in (("Shenzhen", "CHNCXR_"), ("Montgomery", "MCUCXR_")):
        fs = {os.path.basename(f): f for f in pngs if os.path.basename(f).startswith(tag) and "mask" not in f.lower()}
        recs = [(b, "abnormal" if os.path.splitext(b)[0].endswith("_1") else "normal", None) for b in fs]
        yield site, sample(recs), (lambda k, fs=fs: fs.get(k))


def tbx(root):
    c = find(root, "*.csv"); log("TBX csv", c)
    df = pd.read_csv(c[0]); log("TBX columns", list(df.columns))
    imgs = {os.path.basename(f): f for f in find(root, "*.png")}
    recs = [(r["fname"], "normal" if r["image_type"] == "healthy" else "abnormal", None) for _, r in df.iterrows() if r["fname"] in imgs]
    yield "TBX11K", sample(recs), (lambda k: imgs.get(k))


def jsrt(root):
    c = find(root, "*.csv"); log("JSRT csv", c)
    df = pd.read_csv(c[0]); log("JSRT columns", list(df.columns), df.head(3).to_dict("records"))
    imgs = {os.path.basename(f): f for f in find(root, "*.png")}
    stc = next(x for x in df.columns if x.lower() in ("state", "diagnosis", "nodule"))
    fc = next(x for x in df.columns if x.lower() in ("study_id", "filename", "file", "image", "id"))
    recs = []
    for _, r in df.iterrows():
        b = os.path.basename(str(r[fc])); b = b if b.endswith(".png") else os.path.splitext(b)[0] + ".png"
        if b not in imgs:
            continue
        v = str(r[stc]).lower()
        recs.append((b, "normal" if ("non" in v or v in ("0", "normal")) else "abnormal", None))
    yield "JSRT", sample(recs), (lambda k: imgs.get(k))


def guangzhou(root):
    fs = [f for f in find(root, "*.jpeg") if "__MACOSX" not in f and "/chest_xray/chest_xray/" not in f.replace("\\", "/")]
    if not fs:
        fs = [f for f in find(root, "*.jpeg") if "__MACOSX" not in f]
    seen, uniq = set(), {}
    for f in fs:                                        # the mirror stores the set twice; keep one copy per file name
        b = f.replace("\\", "/").split("/")[-2] + "/" + os.path.basename(f)
        if b not in seen:
            seen.add(b); uniq[b] = f
    recs = [(b, "normal" if b.startswith("NORMAL/") else "abnormal", None) for b in uniq]
    yield "Guangzhou", sample(recs), (lambda k: uniq.get(k))


SOURCES = [("NIH", nih), ("CheXpert", chexpert), ("Indiana", indiana),
           ("PadChest", lambda: archive_site("raddar/padchest-chest-xrays-sample", padchest)),
           ("VinDr", lambda: archive_site("xhlulu/vinbigdata", vindr)),
           ("SIIM", lambda: archive_site("xhlulu/siim-covid19-resized-to-512px-jpg", siim)),
           ("Shenzhen", lambda: archive_site("kmader/pulmonary-chest-xray-abnormalities", kmader)),
           ("TBX11K", lambda: archive_site("vbookshelf/tbx11k-simplified", tbx)),
           ("JSRT", lambda: archive_site("raddar/nodules-in-chest-xrays-jsrt", jsrt)),
           ("Guangzhou", lambda: archive_site("paultimothymooney/chest-xray-pneumonia", guangzhou))]

if __name__ == "__main__":
    for name, fn in SOURCES:
        if ONLY and name not in ONLY and not (name == "Shenzhen" and "Montgomery" in ONLY):
            continue
        log("=== source", name)
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc()
            log(f"FAILED {name}: {repr(e)[:300]}")
    log("done")
