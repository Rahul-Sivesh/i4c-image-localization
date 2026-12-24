"""Pack V3 weights for the browser: one JSON, float16 base64, layouts converted for TensorFlow.js (NHWC)."""
import sys, os, json, base64, numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from semirestore.model import load
m = load('v3', sys.argv[1]); w = {k: v.numpy() for k, v in m.state_dict().items()}
out, buf, off = {}, [], 0
def add(n, a):
    global off
    a = np.ascontiguousarray(a).astype('<f2'); out[n] = [list(a.shape), off]; buf.append(a.tobytes()); off += a.size
hwio = lambda a: a.transpose(2, 3, 1, 0)
def dcr(k, C, r):  # torch PixelShuffle channel order -> depthToSpace order, on a conv's outputs
    i = np.array([c * r * r + s for s in range(r * r) for c in range(C)]); return k[i]
for n, a in w.items():
    if '.embed.' in n: continue
    if n.startswith('upsample.0'): a = dcr(a, 64, 2)
    if '.proj.' in n: a = dcr(a, 16, 4)
    add(n, hwio(a) if a.ndim == 4 else a.T if a.ndim == 2 else a)
for j in range(2):  # pixel_unshuffle(4) + 1x1 conv == one 4x4 stride-4 conv
    k = w[f'rc.{j}.embed.weight'][:, :, 0, 0].reshape(64, 16, 4, 4)
    add(f'rc.{j}.embed.weight', k.transpose(2, 3, 1, 0)); add(f'rc.{j}.embed.bias', w[f'rc.{j}.embed.bias'])
json.dump(dict(tensors=out, q90=json.load(open(sys.argv[3]))['0.9'] if len(sys.argv) > 3 else 2.3, data=base64.b64encode(b''.join(buf)).decode()), open(sys.argv[2], 'w'))
print(off, 'params', os.path.getsize(sys.argv[2]) / 2 ** 20, 'MB')
