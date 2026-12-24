"""Does the trust band calibrated on simulated images hold on real chips, and does recalibrating on ONE real SEM image fix it?
The 200 real patches come from 10 source images (20 patches each). Calibrate on one source image, test on the other nine, rotate."""
import json, sys, numpy as np, torch
from semirestore.model import load, normalize
from semirestore.sem_sim import degrade
torch.set_grad_enabled(False)
m = load('v3', sys.argv[1] if len(sys.argv) > 1 else 'weights/model_v3.pth'); q0 = json.load(open('weights/conformal.json'))
G = np.load('data/real_sem.npy').astype('f4'); r = np.random.default_rng(22)
L = np.stack([degrade(g, r, r.uniform(.05, .2), r.uniform(.01, .05)) for g in G]); S = []
for i in range(0, 200, 8):
    y, lb = m(normalize(torch.from_numpy(L[i:i + 8])[:, None]), True); S.append(np.abs(y[:, 0].numpy() - G[i:i + 8]) / np.exp(lb[:, 0].numpy()))
S = np.concatenate(S).reshape(10, 20, -1); out = {}
for a in (.8, .9, .95):
    before = float((S <= q0[str(a)]).mean()); per = [float((S[k] <= q0[str(a)]).mean()) for k in range(10)]; aft, qs = [], []
    for k in range(10):
        q = np.quantile(S[k], a); qs.append(float(q)); aft.append(float((np.delete(S, k, 0) <= q).mean()))
    out[a] = dict(before=before, before_min=min(per), before_max=max(per), after=float(np.mean(aft)), after_min=min(aft), after_max=max(aft), q_sim=q0[str(a)], q_real=float(np.mean(qs))); print(a, out[a])
json.dump(out, open('runs/recal.json', 'w'))
