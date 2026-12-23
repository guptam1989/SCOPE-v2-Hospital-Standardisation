"""Metadata probe for PREREG_cxr.md: full file lists and label CSVs of each Kaggle mirror. Downloads no image."""
import os, sys, json
from kaggle.api.kaggle_api_extended import KaggleApi
api = KaggleApi(); api.authenticate()
SLUGS = ["nih-chest-xrays/data", "ashery/chexpert", "raddar/chest-xrays-indiana-university", "raddar/padchest-chest-xrays-sample",
         "xhlulu/vinbigdata", "xhlulu/siim-covid19-resized-to-512px-jpg", "kmader/pulmonary-chest-xray-abnormalities",
         "vbookshelf/tbx11k-simplified", "raddar/nodules-in-chest-xrays-jsrt", "paultimothymooney/chest-xray-pneumonia"]
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
for slug in SLUGS:
    d = os.path.join(out, slug.replace("/", "__")); os.makedirs(d, exist_ok=True)
    files, tok = [], None
    try:
        for _ in range(3000):
            r = api.dataset_list_files(slug, page_token=tok, page_size=200)
            files += [(f.name, int(getattr(f, "total_bytes", 0) or 0)) for f in r.files]
            tok = getattr(r, "next_page_token", None) or getattr(r, "nextPageToken", None)
            if not tok:
                break
    except Exception as e:
        print(slug, "LIST FAILED", repr(e)[:300], flush=True)
    with open(os.path.join(d, "files.tsv"), "w") as fh:
        fh.writelines(f"{n}\t{b}\n" for n, b in files)
    meta = [n for n, b in files if n.lower().endswith((".csv", ".txt", ".json", ".xlsx")) and b < 80e6]
    print(slug, "files", len(files), "meta", meta[:20], flush=True)
    for n in meta[:20]:
        try:
            api.dataset_download_file(slug, n, path=d, quiet=True)
        except Exception as e:
            print("  meta fail", n, repr(e)[:200], flush=True)
    print("  ->", os.listdir(d), flush=True)
