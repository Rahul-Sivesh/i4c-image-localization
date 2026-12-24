"""Physics-inspired CD-SEM image simulator: clean 256x256 images with known geometry.

I = space + (line-space)*S(d) + edge bloom exp(-|d|/lambda), blurred by the beam PSF, plus slow
charging / shading. d is the signed distance to the nearest pattern edge. Line edges carry
correlated roughness with the Palasantzas PSD (sigma, xi, H)."""
import cv2
import numpy as np

N = 256
P = 32  # working margin


def rough_edge(n, sigma, xi, H, rng):
    L = 4 * n
    f = np.fft.rfftfreq(L)
    psd = 1.0 / (1 + (2 * np.pi * f * xi) ** 2) ** (0.5 + H)
    psd[0] = 0
    z = rng.standard_normal(len(f)) + 1j * rng.standard_normal(len(f))
    e = np.fft.irfft(z * np.sqrt(psd), L)
    return (sigma * e / e.std())[:n]


def smooth_field(n, scale, rng):
    k = max(4, int(n / scale) + 3)
    g = cv2.resize(rng.standard_normal((k, k)).astype("f4"), (n, n), interpolation=cv2.INTER_CUBIC)
    return g / (g.std() + 1e-6)


def sdf_from_mask(m):
    m = (m > 0).astype("u1")
    return (cv2.distanceTransform(m, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - m, cv2.DIST_L2, 5)).astype("f4")


def lines(rng, pitch=None, duty=None, sigma=None, vertical=None):
    n = N + 2 * P
    pitch = pitch or rng.uniform(12, 40)
    duty = duty or rng.uniform(.35, .65)
    sigma = rng.uniform(.3, 1.3) if sigma is None else sigma
    xi, H = rng.uniform(6, 25), rng.uniform(.4, .8)
    x0 = rng.uniform(0, pitch)
    X = np.arange(n, dtype="f4")[None]
    d = np.full((n, n), -1e3, "f4")
    edges = []
    for k in range(-1, int(n / pitch) + 2):
        l = x0 + k * pitch - duty * pitch / 2 + rough_edge(n, sigma, xi, H, rng)
        r = x0 + k * pitch + duty * pitch / 2 + rough_edge(n, sigma, xi, H, rng)
        r = np.maximum(r, l + 2)
        d = np.maximum(d, np.minimum(X - l[:, None], r[:, None] - X).astype("f4"))
        edges.append((l[P:-P] - P, r[P:-P] - P))
    if vertical is None:
        vertical = rng.random() < .5
    return (d if vertical else d.T.copy()), dict(kind="lines", edges=edges, vertical=vertical, pitch=pitch)


def contacts(rng):
    n = N + 2 * P
    p = rng.uniform(16, 40)
    py = p * rng.uniform(.8, 1.2)
    r = p * rng.uniform(.22, .36)
    stag = rng.random() < .5
    Y, X = np.mgrid[0:n, 0:n].astype("f4")
    d = np.full((n, n), -1e3, "f4")
    cdu = rng.uniform(.01, .06)
    for j in range(-1, int(n / py) + 2):
        for i in range(-1, int(n / p) + 2):
            cx = (i + (.5 if stag and j % 2 else 0)) * p + rng.normal(0, .3)
            cy = j * py + rng.normal(0, .3)
            rr = r * (1 + rng.normal(0, cdu))
            x0, x1, y0, y1 = [int(v) for v in (cx - p, cx + p, cy - py, cy + py)]
            s = np.s_[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
            d[s] = np.maximum(d[s], rr - np.hypot(X[s] - cx, Y[s] - cy))
    d += rng.uniform(.1, .5) * smooth_field(n, 6, rng)
    return d, dict(kind="contacts")


def layout(rng, files):
    n = N + 2 * P
    m = None
    for _ in range(6):
        im = cv2.imread(files[rng.integers(len(files))], 0)
        c = int(n * rng.uniform(2.2, 4.5))
        c = min(c, 2047)
        y, x = rng.integers(0, 2048 - c, 2)
        m = cv2.resize(im[y:y + c, x:x + c], (n, n), interpolation=cv2.INTER_AREA) > 127
        if m[P:-P, P:-P].mean() > .08:
            break
    k = rng.integers(4)
    m = np.rot90(m, k).copy()
    d = sdf_from_mask(m) + rng.uniform(.2, 1.) * smooth_field(n, rng.uniform(5, 14), rng)
    return d, dict(kind="layout")


def style(rng):
    a, b = rng.uniform(.08, .45), rng.uniform(.25, .75)
    if rng.random() < .25:
        a, b = b, a
    return dict(space=a, line=b, bloom=rng.uniform(.1, .45), lam=rng.uniform(.8, 2.5),
                psf=rng.uniform(.45, 1.1), shade=rng.uniform(0, .05), grain=rng.uniform(0, .015),
                seed=int(rng.integers(1 << 31)))


def add_defect(d, rng, kind=None):
    """returns modified sdf, defect mask (256x256 bool), kind"""
    n = d.shape[0]
    kind = kind or ["bridge", "open", "protrusion", "particle"][rng.integers(4)]
    s = rng.uniform(1.6, 4.0)
    inner = np.zeros_like(d, bool)
    inner[P + 24:-P - 24, P + 24:-P - 24] = True
    want = {"bridge": (d < -1.5), "open": (d > 1.5), "protrusion": (np.abs(d) < 1), "particle": (d < -1)}[kind]
    c = np.argwhere(want & inner)
    if len(c) == 0:
        c = np.argwhere(inner)
    cy, cx = c[rng.integers(len(c))]
    Y, X = np.mgrid[0:n, 0:n].astype("f4")
    blob = s * rng.uniform(.9, 1.3) - np.hypot((X - cx), (Y - cy) * rng.uniform(.7, 1.3))
    out = np.minimum(d, -blob) if kind == "open" else np.maximum(d, blob)
    return out, blob, kind


def render(d, st):
    rng = np.random.default_rng(st["seed"])
    n = d.shape[0]
    im = st["space"] + (st["line"] - st["space"]) / (1 + np.exp(-np.clip(d / .5, -30, 30)))
    im = im + st["bloom"] * np.exp(-np.abs(d) / np.where(d > 0, st["lam"], st["lam"] * .6))
    im = im + st["grain"] * smooth_field(n, 3, rng) + st["shade"] * smooth_field(n, 120, rng)
    im = cv2.GaussianBlur(im.astype("f4"), (0, 0), st["psf"])
    return np.clip(im[P:-P, P:-P], 0, 1).astype("f4")


def sample(rng, files):
    u = rng.random()
    d, info = lines(rng) if u < .4 else contacts(rng) if u < .65 else layout(rng, files)
    st = style(rng)
    if rng.random() < .3:
        d, _, info["defect"] = add_defect(d, rng)
    return render(d, st), info


def degrade(gt, rng, ss, sg):
    """KLA-like: x2 bicubic (no antialias) -> multiplicative speckle -> additive Gaussian. Not clipped."""
    lr = cv2.resize(gt, (gt.shape[1] // 2, gt.shape[0] // 2), interpolation=cv2.INTER_CUBIC)
    a, b = rng.standard_normal((2,) + lr.shape).astype("f4")
    return (lr * (1 + ss * a) + sg * b).astype("f4")


def vary(g, rng):
    """Training-time appearance randomisation on a clean crop: contrast curve, and bright vias on dim lines."""
    if rng.random() < .5:
        g = np.clip(g, 0, 1) ** np.float32(rng.uniform(.6, 1.8))
    if rng.random() < .35:
        n = g.shape[0]
        g = g * rng.uniform(.25, .7) + rng.uniform(.02, .12)
        on = np.argwhere(g > np.quantile(g, .6))
        Y, X = np.mgrid[0:n, 0:n].astype("f4")
        rad, peak, soft = rng.uniform(2.2, 6), rng.uniform(.5, .95), rng.uniform(.5, 1.3)
        gap = 2 * rad + rng.uniform(1.5, 6)
        for _ in range(rng.integers(1, 9)):
            cy, cx = on[rng.integers(len(on))]
            dy, dx = (gap, 0) if rng.random() < .5 else (0, gap)
            for k in range(rng.integers(1, 4)):
                r = rad * rng.uniform(.9, 1.1)
                a = 1 / (1 + np.exp(-np.clip((r - np.hypot(X - cx - k * dx, Y - cy - k * dy)) / soft, -30, 30)))
                g = np.maximum(g, peak * rng.uniform(.9, 1.05) * a + g * (1 - a))
    return np.clip(g, 0, 1).astype("f4")
