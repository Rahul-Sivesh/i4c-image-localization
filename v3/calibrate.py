"""Split-conformal scaling of the uncertainty head on 100 held-out simulated images."""
import json, numpy as np, torch
from semirestore.model import load, normalize
from semirestore.sem_sim import degrade
torch.set_grad_enabled(False)
m = load('v3', 'weights/model_v3.pth'); G = np.load('data/sem_cal.npy').astype('f4'); r = np.random.default_rng(21); R = []
for g in G:
    y, lb = m(normalize(torch.from_numpy(degrade(g, r, r.uniform(.05, .2), r.uniform(.01, .05)))[None, None]), True)
    R.append((np.abs(y[0, 0].numpy() - g) / np.exp(lb[0, 0].numpy())).ravel())
R = np.concatenate(R); q = {str(a): float(np.quantile(R, a)) for a in (.8, .9, .95)}; json.dump(q, open('weights/conformal.json', 'w')); print(q)
