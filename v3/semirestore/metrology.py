"""Metrics a fab cares about: edge placement, CD bias, line-edge roughness, die-to-die defect detection."""
import cv2
import numpy as np


def find_edges(im, nominal, half=5):
    """im: vertical lines. nominal: list of mean edge x positions. Returns [edge][row] sub-pixel bloom peak."""
    s = cv2.GaussianBlur(im.astype("f4"), (0, 0), sigmaX=1.0, sigmaY=.01)
    H, W = s.shape
    rows = np.arange(H)
    out = []
    for x in nominal:
        lo = int(round(x)) - half
        w = s[:, lo:lo + 2 * half + 1]
        k = np.clip(w.argmax(1), 1, 2 * half - 1)
        a, b, c = w[rows, k - 1], w[rows, k], w[rows, k + 1]
        den = a - 2 * b + c
        off = np.where(np.abs(den) > 1e-9, .5 * (a - c) / np.where(np.abs(den) > 1e-9, den, 1), 0)
        out.append(lo + k + np.clip(off, -.5, .5))
    return np.array(out)


def line_metrics(im, gt, edges):
    """Compared with the same algorithm on the clean image, so only restoration error is measured."""
    L = [(l, r) for l, r in edges if l.mean() > 9 and r.mean() < gt.shape[1] - 10]
    half = int(np.clip(min(np.diff(sorted([e.mean() for p in L for e in p]))) / 2, 2, 5))
    nom = [e.mean() for p in L for e in p]
    e, g = find_edges(im, nom, half), find_edges(gt, nom, half)
    cd, cdg = e[1::2] - e[::2], g[1::2] - g[::2]
    ler = lambda q: 3 * np.mean([(v - np.polyval(np.polyfit(np.arange(len(v)), v, 1), np.arange(len(v)))).std() for v in q])
    return dict(epe=float(np.sqrt(((e - g) ** 2).mean())), cd_bias=float((cd - cdg).mean()),
                cd_err=float(np.abs(cd.mean(1) - cdg.mean(1)).mean()), ler=float(ler(e)), ler_gt=float(ler(g)))


def d2d_score(a, b):
    """Die-to-die statistic: strongest smoothed difference between two restored dies."""
    d = cv2.GaussianBlur(np.abs(a - b), (0, 0), 1.0)[4:-4, 4:-4]
    return float(d.max())


def auc(pos, neg):
    p, n = np.asarray(pos)[:, None], np.asarray(neg)[None]
    return float((p > n).mean() + .5 * (p == n).mean())
