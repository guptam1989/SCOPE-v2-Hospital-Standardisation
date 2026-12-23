"""SCOPE phase 1: label-free input harmonisation (no model, no labels)."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def otsu(g):
    h, _ = np.histogram(g, 256, (0, 256)); p = h / h.sum(); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w))
    if not np.isfinite(sb).any():          # constant (blank) image
        return int(g.mean())
    return int(np.nanargmax(sb))


def ct_roi(img):
    """Body mask (Otsu, largest component, holes filled); zero outside the body (text, rulers, table,
    borders), crop to the body box, percentile intensity normalisation inside the mask, pad to square."""
    g = np.asarray(img.convert("L"), dtype=np.float32)
    m = ndi.binary_opening(g > otsu(g), iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        return img.convert("RGB")
    big = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    big = ndi.binary_fill_holes(ndi.binary_closing(big, iterations=3))
    if big.mean() < 0.05:                       # already a tight crop: keep the image, normalise only
        big = np.ones_like(big)
    ys, xs = np.where(big)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    v = g[big]; lo, hi = np.percentile(v, 1), np.percentile(v, 99)
    out = (np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255) * big)[y0:y1, x0:x1]
    h, w = out.shape; S = max(h, w)
    sq = np.zeros((S, S), np.float32); sq[(S - h) // 2:(S - h) // 2 + h, (S - w) // 2:(S - w) // 2 + w] = out
    return Image.fromarray(sq.astype(np.uint8)).convert("RGB")


_M1 = np.array([[0.3811, 0.5783, 0.0402], [0.1967, 0.7244, 0.0782], [0.0241, 0.1288, 0.8444]])
_M2 = np.array([[1, 1, 1], [1, 1, -2], [1, -1, 0]]) * np.array([[1 / np.sqrt(3)], [1 / np.sqrt(6)], [1 / np.sqrt(2)]])


def rgb2lab(a):
    """Reinhard l-alpha-beta space."""
    return np.log10(np.clip(a.reshape(-1, 3) / 255.0 @ _M1.T, 1e-4, None)) @ _M2.T


def lab2rgb(l, shape):
    lms = 10 ** (l @ np.linalg.inv(_M2).T)
    return np.clip(lms @ np.linalg.inv(_M1).T * 255, 0, 255).reshape(shape).astype(np.uint8)


def reinhard(img, ref):
    """Match per-image l-alpha-beta mean and spread to fixed reference statistics ref = (mean, std)."""
    a = np.asarray(img.convert("RGB"), dtype=np.float64)
    l = rgb2lab(a); mu, sd = l.mean(0), l.std(0) + 1e-6
    return Image.fromarray(lab2rgb((l - mu) / sd * ref[1] + ref[0], a.shape))
