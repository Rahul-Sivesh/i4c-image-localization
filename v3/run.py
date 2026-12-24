#!/usr/bin/env python
"""python run.py <input-dir> <output-dir> [--model v3|v3-kla|v2|v2-retrained] [--uncertainty]
Restores every .npy in <input-dir>; writes float32 .npy (2x size, 0..1) with the same file name."""
import argparse, glob, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'deploy')]
p = argparse.ArgumentParser(); p.add_argument('input_dir'); p.add_argument('output_dir')
p.add_argument('--model', default='v3', choices=['v3', 'v3-kla', 'v2', 'v2-retrained']); p.add_argument('--uncertainty', action='store_true')
a = p.parse_args()
fs = sorted(glob.glob(os.path.join(a.input_dir, '*.npy')))
if not fs: sys.exit(f'no .npy files in {a.input_dir}')
os.makedirs(a.output_dir, exist_ok=True)
if a.model == 'v3':
    from engine import Engine
    f = Engine()
else:
    import json, torch
    from semirestore.model import load, normalize
    m = load('v3' if a.model == 'v3-kla' else 'v2', os.path.join(ROOT, 'weights', {'v3-kla': 'model_v3_kla.pth', 'v2': 'model_v2_best.pth', 'v2-retrained': 'model_v2_retrained.pth'}[a.model]))
    if a.model == 'v3-kla': q90 = json.load(open(os.path.join(ROOT, 'results_kla', 'info.json')))['trust_scale']
    def f(x):
        with torch.no_grad():
            z = normalize(torch.from_numpy(x.astype('f4'))[None, None])
            if a.model != 'v3-kla': return m(z)[0, 0].numpy(), None
            y, s = m(z, True); return y[0, 0].numpy(), (q90 * s.exp())[0, 0].numpy()
t = time.time()
for q in fs:
    y, u = f(np.load(q)); n = os.path.basename(q)
    np.save(os.path.join(a.output_dir, n), y.astype('f4'))
    if a.uncertainty and u is not None: np.save(os.path.join(a.output_dir, n[:-4] + '_halfwidth90.npy'), u.astype('f4'))
print(f'{len(fs)} images, {(time.time() - t) / len(fs) * 1e3:.1f} ms each -> {a.output_dir}')
