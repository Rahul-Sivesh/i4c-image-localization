"""Inference engine used by the CLI, the REST service and the tests. Needs only numpy + onnxruntime."""
import json, os
import numpy as np
import onnxruntime as ort

HERE = os.path.dirname(os.path.abspath(__file__))
WDIR = os.path.join(HERE, '..', 'weights')
T, OV = 128, 16          # tile size and overlap, low-resolution pixels


class Engine:
    def __init__(self, path=None):
        self.s = ort.InferenceSession(path or os.path.join(WDIR, 'model_v3.onnx'), providers=['CPUExecutionProvider'])
        q = os.path.join(WDIR, 'conformal.json')
        self.q90 = json.load(open(q))['0.9'] if os.path.exists(q) else 2.3

    @staticmethod
    def check(a):
        a = np.asarray(a)
        if a.ndim == 3 and 1 in (a.shape[0], a.shape[-1]):
            a = a[0] if a.shape[0] == 1 else a[..., 0]
        if a.ndim != 2:
            raise ValueError(f'expected one grayscale image (H, W), got shape {a.shape}')
        if min(a.shape) < 16 or max(a.shape) > 2048:
            raise ValueError(f'image sides must be 16 to 2048 pixels, got {a.shape}')
        a = a.astype('f4') / (255. if a.dtype == np.uint8 else 65535. if a.dtype == np.uint16 else 1.)
        if not np.isfinite(a).all():
            raise ValueError('image contains NaN or infinite values')
        return a

    def __call__(self, a):
        """returns restored (2H, 2W) in [0,1] and the 90% error half-width per pixel"""
        a = self.check(a)
        H, W = a.shape
        ph, pw = max(0, T - H), max(0, T - W)
        x = np.pad(a, ((0, ph), (0, pw)), mode='symmetric' if min(H, W) >= max(ph, pw) else 'wrap')
        h, w = x.shape
        pos = lambda n: sorted({*range(0, n - T, T - OV), n - T})
        out, unc, wt = (np.zeros((2 * h, 2 * w), 'f4') for _ in range(3))
        r = np.minimum(np.arange(2 * T) + 1, np.arange(2 * T)[::-1] + 1).clip(max=2 * OV).astype('f4')
        k = np.outer(r, r)
        for i in pos(h):
            for j in pos(w):
                y, b = self.s.run(None, {'image': x[None, None, i:i + T, j:j + T]})
                s = np.s_[2 * i:2 * i + 2 * T, 2 * j:2 * j + 2 * T]
                out[s] += k * y[0, 0]; unc[s] += k * b[0, 0]; wt[s] += k
        c = np.s_[:2 * H, :2 * W]
        return np.clip(out / wt, 0, 1)[c], (self.q90 * unc / wt)[c]
