"""python evaluate_all.py [img line d2d unc attn noise frames]
STAGE=1 (default): baselines + every stage-1 network.  STAGE=2: only the two final networks, merged into runs/eval.json."""
import json, sys, time, glob, cv2, numpy as np, torch, os
from skimage.metrics import structural_similarity as SSIM
from skimage.restoration import denoise_nl_means
from semirestore import sem_sim as S, metrology as M
from semirestore.model import load, normalize
from make_data import TE
torch.set_grad_enabled(False)
try: import bm3d as B3
except Exception: B3 = None
E = json.load(open('runs/eval.json')) if os.path.exists('runs/eval.json') else {}
up = lambda x: np.clip(cv2.resize(x, (2 * x.shape[1], 2 * x.shape[0]), interpolation=cv2.INTER_CUBIC), 0, 1)
psnr = lambda a, b: float(-10 * np.log10(((a - b) ** 2).mean()))
def gmsd(a, b):
    k = np.array([[1, 0, -1]] * 3, 'f4') / 3; f = lambda x: np.hypot(cv2.filter2D(x, -1, k), cv2.filter2D(x, -1, k.T))
    a, b = [f(cv2.resize(z, (128, 128), interpolation=cv2.INTER_AREA)) for z in (a, b)]; c = .0026
    return float(((2 * a * b + c) / (a * a + b * b + c)).std())
STAGE = os.environ.get('STAGE', '1'); MAIN = 'V3 (proposed)' if STAGE == '1' else 'V3 final'
nets = {}
for n, k, p in (('V2 (submitted)', 'v2', 'v2_submitted'), ('V2 fine-tuned', 'v2', 'v2_ft'), ('V2 + edge loss', 'v2', 'v2_edge'), ('V3 dot attention', 'v3', 'v3_dot'), ('V3 (proposed)', 'v3', 'v3_full')) if STAGE == '1' else (('V2 final', 'v2', 'v2_final'), ('V3 final', 'v3', 'v3_final')):
    if os.path.exists(f'runs/{p}.pth'): nets[n] = load(k, f'runs/{p}.pth').to(memory_format=torch.channels_last)
def fwd(m, L): return np.concatenate([m(normalize(torch.from_numpy(L[i:i + 8])[:, None]).to(memory_format=torch.channels_last))[:, 0].numpy() for i in range(0, len(L), 8)])
def tta(m, L):
    o = 0
    for k in range(4):
        for f in (0, 1):
            x = np.rot90(L, k, (1, 2)); x = x[:, :, ::-1] if f else x
            y = fwd(m, x.copy()); y = y[:, :, ::-1] if f else y; o = o + np.rot90(y, -k, (1, 2))
    return (o / 8).astype('f4')
def methods(L, sg, full=True, b3=False):
    r = {'Bicubic': np.stack([up(x) for x in L])}
    if STAGE == '2': full = b3 = False
    if b3 and B3 and not full: r['BM3D + bicubic'] = np.stack([up(B3.bm3d(x, s).astype('f4')) for x, s in zip(L, sg)])
    if full:
        r['NLM + bicubic'] = np.stack([up(denoise_nl_means(x, patch_size=5, patch_distance=9, h=.7 * s, sigma=s, fast_mode=True).astype('f4')) for x, s in zip(L, sg)])
        if B3: r['BM3D + bicubic'] = np.stack([up(B3.bm3d(x, s).astype('f4')) for x, s in zip(L, sg)])
    for n, m in nets.items(): r[n] = fwd(m, L)
    if full and 'V3 (proposed)' in nets: r['V3 + self-ensemble'] = tta(nets['V3 (proposed)'], L)
    return r
sets = {'sem_sim': np.load('data/sem_test.npy').astype('f4'), 'real_sem': np.load('data/real_sem.npy'), 'bsds': np.load('data/bsds_test.npy'), 'urban': np.load('data/urban100.npy')}
def noisy(G, seed, lv):
    r = np.random.default_rng(seed); L, s = [], []
    for g in G:
        a, b = (r.uniform(.05, .2), r.uniform(.01, .05)) if lv == 'nominal' else (.3, .1)
        L.append(S.degrade(np.ascontiguousarray(g), r, a, b)); s.append(float(np.sqrt(a * a * (g ** 2).mean() + b * b)))
    return np.stack(L), s
want = sys.argv[1:] or ['img', 'line', 'd2d', 'unc', 'attn']
fig = {}
if 'img' in want:
    for sn, G in sets.items():
        for lv in ('nominal', 'severe'):
            if lv == 'severe' and sn not in ('sem_sim', 'real_sem'): continue
            t = time.time(); L, s = noisy(G, 7, lv); R = methods(L, s, lv == 'nominal'); out = E.get(f'{sn}/{lv}', {})
            if STAGE == '2' and lv == 'severe': R['BM3D + bicubic'] = np.stack([up(B3.bm3d(x, q).astype('f4')) for x, q in zip(L, s)])
            for n, r in R.items():
                r = np.clip(r, 0, 1)
                out[n] = dict(psnr=[psnr(a, b) for a, b in zip(r, G)], ssim=[float(SSIM(b, a, data_range=1.)) for a, b in zip(r, G)], gmsd=[gmsd(a, b) for a, b in zip(r, G)])
                print(sn, lv, f'{n:20s}', *[round(float(np.mean(out[n][k])), 4) for k in ('psnr', 'ssim', 'gmsd')], flush=True)
            E[f'{sn}/{lv}'] = out
            if lv == 'nominal':
                I = {'sem_sim': [2, 6, 12], 'real_sem': [5, 80, 130], 'bsds': [3], 'urban': [10, 11]}[sn]
                for i in I: fig[f'{sn}_{i}_GT'] = G[i]; fig[f'{sn}_{i}_LR'] = L[i]; [fig.__setitem__(f'{sn}_{i}_{n}', r[i]) for n, r in R.items()]
            print('sec', time.time() - t)
    if STAGE == '2': fig = {**np.load('runs/fig.npz'), **fig}
    np.savez_compressed('runs/fig.npz', **fig)
if 'line' in want:
    r = np.random.default_rng(5); G, ed = [], []
    for i in range(80):
        d, inf = S.lines(r, pitch=r.uniform(18, 38), duty=r.uniform(.4, .6), sigma=r.uniform(.4, 1.1), vertical=True)
        st = S.style(r); st['bloom'] = r.uniform(.25, .45); st['space'] = min(st['space'], .4); st['line'] = min(st['line'], .55); G.append(S.render(d, st)); ed.append(inf['edges'])
    G = np.stack(G); L, s = noisy(G, 8, 'nominal'); R = methods(L, s); R['Clean reference'] = G; E.setdefault('line', {})
    for n, q in R.items():
        E['line'][n] = [M.line_metrics(a, g, e) for a, g, e in zip(q, G, ed)]; v = E['line'][n]
        print('line', f'{n:20s}', {k: round(float(np.mean([z[k] for z in v])), 4) for k in v[0]}, flush=True)
if 'd2d' in want:
    r = np.random.default_rng(6); A, Bd, C, mk, kd = [], [], [], [], []
    for i in range(200):
        u = r.random(); d, _ = S.lines(r) if u < .4 else S.contacts(r) if u < .65 else S.layout(r, TE)
        st = S.style(r); d2, blob, k = S.add_defect(d, r, ['bridge', 'open', 'protrusion', 'particle'][i % 4])
        A.append(S.render(d, st)); Bd.append(S.render(d2, st)); kd.append(k)
    A, Bd = np.stack(A), np.stack(Bd); q = np.random.default_rng(9); la, lb, lc = [], [], []; ss = []
    for a, b in zip(A, Bd):
        x, y = q.uniform(.05, .2), q.uniform(.01, .05); la.append(S.degrade(a, q, x, y)); lb.append(S.degrade(b, q, x, y)); lc.append(S.degrade(a, q, x, y)); ss.append(float(np.sqrt(x * x * (a ** 2).mean() + y * y)))
    RA, RB, RC = [methods(np.stack(z), ss, False, True) for z in (la, lb, lc)]; RA['Clean reference'] = A; RB['Clean reference'] = Bd; RC['Clean reference'] = A; E.setdefault('d2d', {})
    D = np.abs(Bd - A)
    if MAIN in nets:
        U = np.concatenate([np.exp(nets[MAIN](normalize(torch.from_numpy(np.stack(lb[i:i + 8]))[:, None]), True)[1][:, 0].numpy()) for i in range(0, len(lb), 8)])
        m0 = D > .5 * D.max((1, 2), keepdims=True); E['d2d_unc_ratio'] = float(np.median([U[i][m0[i]].mean() / U[i].mean() for i in range(len(U))])); print('uncertainty at defects / image mean', E['d2d_unc_ratio'])
    for n in RA:
        p = [M.d2d_score(a, b) for a, b in zip(RA[n], RB[n])]; g = [M.d2d_score(a, c) for a, c in zip(RA[n], RC[n])]
        m = D > .5 * D.max((1, 2), keepdims=True); ret = [float((RB[n][i] - RA[n][i])[m[i]] @ np.sign(Bd - A)[i][m[i]] / D[i][m[i]].sum()) for i in range(len(A))]
        th = np.quantile(g, .95); E['d2d'][n] = dict(auc=M.auc(p, g), det5=float((np.array(p) > th).mean()), ret=float(np.mean(ret)), pos=p, neg=g, kind=kd, by={k: float((np.array(p) > th)[np.array(kd) == k].mean()) for k in set(kd)})
        print('d2d', f'{n:20s}', {k: E['d2d'][n][k] for k in ('auc', 'det5', 'ret', 'by')}, flush=True)
if 'unc' in want and MAIN in nets:
    m = nets[MAIN]; UK = 'unc' if STAGE == '1' else 'unc_final'
    def eb(G, seed, lv='nominal'):
        L, _ = noisy(G, seed, lv); e, b = [], []
        for i in range(0, len(L), 8):
            y, lb = m(normalize(torch.from_numpy(L[i:i + 8])[:, None]), True); e.append(np.abs(y[:, 0].numpy() - G[i:i + 8])); b.append(np.exp(lb[:, 0].numpy()))
        return np.concatenate(e), np.concatenate(b)
    e, b = eb(np.load('data/sem_cal.npy').astype('f4'), 21); q = {a: float(np.quantile(e / b, a)) for a in (.8, .9, .95)}; E[UK] = dict(q=q); print('conformal q', q)
    for sn, lv in (('sem_sim', 'nominal'), ('sem_sim', 'severe'), ('real_sem', 'nominal'), ('real_sem', 'severe'), ('bsds', 'nominal'), ('urban', 'nominal')):
        e, b = eb(sets[sn], 22, lv); o = {str(a): float((e <= q[a] * b).mean()) for a in q}
        hw = np.quantile(b.reshape(len(b), -1), .9, axis=1)[:, None, None]; t = b >= hw; o['err_in_top10'] = float((e * t).sum() / e.sum())
        best = e >= np.quantile(e.reshape(len(e), -1), .9, axis=1)[:, None, None]; o['oracle_top10'] = float((e * best).sum() / e.sum())
        o['mean_halfwidth'] = float(q[.9] * b.mean()); o['img_corr'] = float(np.corrcoef(b.mean((1, 2)), e.mean((1, 2)))[0, 1])
        bins = np.quantile(b, np.linspace(0, 1, 11)); ix = np.clip(np.digitize(b, bins) - 1, 0, 9); o['rel'] = [[float(b[ix == k].mean()), float(e[ix == k].mean())] for k in range(10)]
        E[UK][f'{sn}/{lv}'] = o; print('unc', sn, lv, {k: v for k, v in o.items() if k != 'rel'}, flush=True)
if 'attn' in want:
    L, _ = noisy(sets['sem_sim'][:40], 31, 'nominal'); G2 = sets['sem_sim'][:40]; E.setdefault('attn', {})
    for n in ('V3 dot attention', 'V3 (proposed)', 'V3 final'):
        if n not in nets: continue
        for j in (0, 1):
            m = nets[n].rc[j]; hold = []; f0 = m.attention; m.attention = lambda s, f0=f0: (lambda r: (hold.append(r[0]), r)[1])(f0(s)); fwd(nets[n], L[:8]); fwd(nets[n], L[8:16]); m.attention = f0
            A = torch.cat(hold).mean(1).numpy(); same, lift = [], []
            for i in range(len(A)):
                a = A[i]; q = a / np.linalg.norm(a, axis=1, keepdims=True); same.append((q @ q.T)[~np.eye(1024, dtype=bool)].mean())
                P8 = G2[i].reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).reshape(1024, 64); d = ((P8[:, None] - P8[None]) ** 2).mean(-1); np.fill_diagonal(d, np.nan); w = a.copy(); np.fill_diagonal(w, 0); w /= w.sum(1, keepdims=True) + 1e-9
                lift.append(np.nansum(w * np.nan_to_num(d), 1).mean() / np.nanmean(d))
            E['attn'][f'{n}/{j}'] = dict(query_similarity=float(np.mean(same)), patch_dist_ratio=float(np.mean(lift))); print('attn', n, j, E['attn'][f'{n}/{j}'], flush=True)
if 'noise' in want:   # gain against noise strength, 50 simulated + 50 real images
    E['noise'] = []
    for a in (.05, .1, .15, .2, .25, .3, .35, .4):
        o = dict(ss=a)
        for sn in ('sem_sim', 'real_sem'):
            G = sets[sn][::4]; r = np.random.default_rng(41); L = np.stack([S.degrade(np.ascontiguousarray(g), r, a, .3 * a) for g in G]); s = [float(np.sqrt(a * a * (g ** 2).mean() + (.3 * a) ** 2)) for g in G]
            R = methods(L, s)
            if sn == 'sem_sim': R['BM3D + bicubic'] = np.stack([up(B3.bm3d(x, q).astype('f4')) for x, q in zip(L, s)])
            o[sn] = {n: float(np.mean([psnr(np.clip(x, 0, 1), g) for x, g in zip(q, G)])) for n, q in R.items()}
        E['noise'].append(o); print('noise', o, flush=True)
if 'frames' in want:  # how many averaged scans does plain enlargement need to match one restored scan?
    E['frames'] = {}
    for sn in ('sem_sim', 'real_sem'):
        G = sets[sn]; r = np.random.default_rng(43); acc = 0; o = {}; F = {}
        for k in range(1, 65):
            L = np.stack([S.degrade(np.ascontiguousarray(g), r, .15, .04) for g in G]); acc = acc + L
            if k == 1: o['V3 final, 1 frame'] = float(np.mean([psnr(np.clip(x, 0, 1), g) for x, g in zip(fwd(nets[MAIN], L), G)]))
            if k in (1, 2, 4, 8, 16, 32, 64): F[k] = float(np.mean([psnr(up((x / k).astype('f4')), g) for x, g in zip(acc, G)]))
        o['bicubic'] = F; E['frames'][sn] = o; print('frames', sn, o, flush=True)
json.dump(E, open('runs/eval.json', 'w'))
