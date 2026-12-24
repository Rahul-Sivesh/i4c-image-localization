"""Fine-tune from the submitted V2 weights.
python train_v3.py --arch {v2,v3} --edge {0,1} --name NAME --steps N
Stage 2 (wide noise): --init runs/<stage1>.pth --smax .4 --gmax .12 --vary --lr 2e-4"""
import argparse, time, json, numpy as np, torch, cv2
from semirestore.model import RestorationNetV2, RestorationNetV3, normalize
from semirestore.sem_sim import degrade, vary
from semirestore import losses as L
a = argparse.ArgumentParser()
a.add_argument('--arch'); a.add_argument('--edge', type=float, default=0); a.add_argument('--name')
a.add_argument('--steps', type=int, default=3500); a.add_argument('--bs', type=int, default=8)
a.add_argument('--ps', type=int, default=64); a.add_argument('--lr', type=float, default=3e-4)
a.add_argument('--init', default='runs/v2_submitted.pth')
a.add_argument('--vary', action='store_true'); a.add_argument('--smax', type=float, default=.25); a.add_argument('--gmax', type=float, default=.06)
a = a.parse_args()
torch.manual_seed(0); rng = np.random.default_rng(0)
sem = np.load('data/sem_train.npy', mmap_mode='r'); nat = np.load('data/bsds_train.npy', mmap_mode='r')
H = 2 * a.ps


def batch():
    x, y = [], []
    for i in range(a.bs):
        if i < a.bs * 5 // 8:
            s, k = sem[rng.integers(len(sem))], 1.
        else:
            s, k = nat[rng.integers(len(nat))], 1 / 255.
        r, c = rng.integers(0, s.shape[0] - H + 1), rng.integers(0, s.shape[1] - H + 1)
        g = np.asarray(s[r:r + H, c:c + H]).astype('f4') * k
        if a.vary and k == 1.: g = vary(g, rng)
        g = np.rot90(g, rng.integers(4))
        if rng.random() < .5: g = g[:, ::-1]
        g = g.copy()
        x.append(degrade(g, rng, rng.uniform(0, a.smax), rng.uniform(0, a.gmax))); y.append(g)
    return normalize(torch.from_numpy(np.stack(x))[:, None]), torch.from_numpy(np.stack(y))[:, None]


V = {}
r2 = np.random.default_rng(99)
for n, g in (('sem', np.load('data/sem_val.npy').astype('f4')), ('nat', nat[:40, 32:288, 100:356].astype('f4') / 255)):
    V[n] = (normalize(torch.from_numpy(np.stack([degrade(np.ascontiguousarray(q), r2, r2.uniform(.05, .2), r2.uniform(.01, .05)) for q in g]))[:, None]), torch.from_numpy(g)[:, None])

g = np.load('data/sem_val.npy').astype('f4')
V['severe'] = (normalize(torch.from_numpy(np.stack([degrade(np.ascontiguousarray(q), r2, .3, .1) for q in g]))[:, None]), torch.from_numpy(g)[:, None])


@torch.no_grad()
def val(m):
    m.eval(); r = {}
    for n, (x, y) in V.items():
        e = torch.cat([((m(x[i:i + 10]) - y[i:i + 10]) ** 2).mean((1, 2, 3)) for i in range(0, len(x), 10)])
        r[n] = float((-10 * e.log10()).mean())
    m.train(); return r


m = {'v2': RestorationNetV2, 'v3': RestorationNetV3}[a.arch]()
miss, unexp = m.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=True)['model_state_dict'], strict=False)
print('new params:', len(miss), 'unexpected:', len(unexp), 'total', sum(p.numel() for p in m.parameters()), flush=True)
m = m.to(memory_format=torch.channels_last)
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * (.02 + .98 * .5 * (1 + np.cos(np.pi * s / a.steps))))
log = [dict(step=0, **val(m))]; print(log[-1], flush=True); t0 = time.time()
for s in range(1, a.steps + 1):
    x, y = batch(); x = x.to(memory_format=torch.channels_last)
    if a.arch == 'v3':
        p, lb = m(x, True); loss = L.v2_loss(p, y) + .05 * L.laplace_nll(p, y, lb)
    else:
        p = m(x); loss = L.v2_loss(p, y)
    if a.edge: loss = loss + a.edge * L.edge_loss(p, y)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
    if s % 250 == 0 or s == a.steps:
        log.append(dict(step=s, loss=float(loss.detach()), sec=time.time() - t0, **val(m))); print(log[-1], flush=True)
        json.dump(log, open(f'runs/{a.name}.json', 'w'))
        torch.save(dict(model_state_dict=m.state_dict(), step=s, args=vars(a)), f'runs/{a.name}.pth')
