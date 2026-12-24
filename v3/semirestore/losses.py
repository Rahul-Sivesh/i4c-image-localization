import torch
import torch.nn.functional as F


def _win(c=1.5, k=11):
    x = torch.arange(k).float() - k // 2
    g = torch.exp(-x ** 2 / (2 * c * c))
    return g / g.sum()


def ssim_loss(p, t):
    g = _win()
    n = p.shape[0]
    z = torch.cat([p, t, p * p, t * t, p * t])
    z = F.conv2d(F.conv2d(z, g.view(1, 1, 1, -1), padding=(0, 5)), g.view(1, 1, -1, 1), padding=(5, 0))
    mp, mt, pp, tt, pt = z.split(n)
    a, b = .01 ** 2, .03 ** 2
    s = ((2 * mp * mt + a) * (2 * (pt - mp * mt) + b)) / ((mp ** 2 + mt ** 2 + a) * (pp - mp ** 2 + tt - mt ** 2 + b))
    return 1 - s.mean()


def v2_loss(p, t):
    return .85 * F.l1_loss(p, t) + .15 * ssim_loss(p, t)


def edge_loss(p, t):
    """Edge-placement term: match finite-difference gradients, weighted to where edges are."""
    out = 0
    for d in (2, 3):
        gp, gt = p.diff(dim=d), t.diff(dim=d)
        w = gt.abs()
        w = 1 + 4 * w / (w.amax((2, 3), keepdim=True) + 1e-6)
        out = out + (w * (gp - gt).abs()).mean()
    return out / 2


def laplace_nll(p, t, logb):
    return ((p.detach() - t).abs() * torch.exp(-logb) + logb).mean()
