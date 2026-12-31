import io
import numpy as np
from PIL import Image, ImageFilter

S = 256

def rgb256(png):
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB").resize((S, S), Image.BILINEAR)).astype(np.float32)

def _plane(rgb):
    h, w = rgb.shape[:2]; yy, xx = np.mgrid[0:h, 0:w]; r = 8
    b = np.zeros((h, w), bool); b[:r] = b[-r:] = True; b[:, :r] = b[:, -r:] = True
    A = np.c_[xx[b] / w, yy[b] / h, np.ones(b.sum())]; Y = rgb[b]; keep = np.ones(len(Y), bool)
    for _ in range(3):
        c, *_ = np.linalg.lstsq(A[keep], Y[keep], rcond=None)
        e = np.abs(A @ c - Y).max(1); keep = e <= max(6.0, 2.5 * float(np.median(e)))
    bg = (np.c_[xx.ravel() / w, yy.ravel() / h, np.ones(h * w)] @ c).reshape(h, w, 3)
    return bg, float(np.median(e[keep])) if keep.any() else 0.0, b

def _morph(m, grow, shrink):
    im = Image.fromarray(m.astype(np.uint8) * 255)
    if grow: im = im.filter(ImageFilter.MaxFilter(2 * grow + 1))
    if shrink: im = im.filter(ImageFilter.MinFilter(2 * shrink + 1))
    return np.asarray(im) > 127

def _fill(m):
    im = np.pad(~m, 1, constant_values=True); seen = np.zeros_like(im); seen[0, 0] = True
    while True:
        g = seen.copy(); g[1:] |= seen[:-1]; g[:-1] |= seen[1:]; g[:, 1:] |= seen[:, :-1]; g[:, :-1] |= seen[:, 1:]; g &= im
        if (g == seen).all(): break
        seen = g
    return ~seen[1:-1, 1:-1]

def _seg(rgb, bg, noise, b, k):
    d = np.abs(rgb - bg).max(-1); cut = k * max(18.0, 3 * noise + 8)
    l, lb = rgb.mean(-1), bg.mean(-1)
    tint = np.abs((rgb - l[..., None]) - (bg - lb[..., None])).max(-1)
    shadow = (l < .98 * lb) & (l > .45 * lb) & (tint < 12) & (d < 4 * cut)
    m = (d > cut) & ~shadow
    m = _fill(_morph(_morph(m, 0, 1), 4, 3))
    if m.sum() < 80 or m[b].mean() > .5: return None
    return m

def aspect(m):
    ys, xs = np.nonzero(m); return float((xs.max() - xs.min() + 1) / (ys.max() - ys.min() + 1))

def render_mask(rgb):
    return (255 - rgb).max(-1) > 8
