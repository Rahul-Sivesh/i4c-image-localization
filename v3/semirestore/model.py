"""RestorationNet models.

RestorationNetV2 : the network submitted to the i4C / KLA hackathon (unchanged).
RestorationNetV3 : V2 backbone (same layer names, so V2 weights load directly)
                   + RepetitionContext blocks  (long-range, pattern-repetition prior)
                   + decoupled uncertainty head (per-pixel error scale).
Both added parts start as an exact no-op on the image output, so V3 at step 0 == V2.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NOISY_MEAN, NOISY_STD = 0.433536, 0.284787


class ResidualBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.ReLU(inplace=True),
                                   nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.block(x)


class RestorationNetV2(nn.Module):
    def __init__(self, nf=64, nb=8):
        super().__init__()
        self.head = nn.Conv2d(1, nf, 3, padding=1)
        self.body = nn.Sequential(*[ResidualBlock(nf) for _ in range(nb)])
        self.body_conv = nn.Conv2d(nf, nf, 3, padding=1)
        self.upsample = nn.Sequential(nn.Conv2d(nf, nf * 4, 3, padding=1), nn.PixelShuffle(2),
                                      nn.ReLU(inplace=True))
        self.tail = nn.Conv2d(nf, 1, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        f = f + self.body_conv(self.body(f))
        return torch.sigmoid(self.tail(self.upsample(f)))


class RepetitionContext(nn.Module):
    """Global attention over 4x4-pixel tokens.

    mode='sim' (proposed): one tied projection gives both query and key, unit length, with a learned
      sharpness per head. Every token must therefore attend to tokens that look like itself, so distant
      copies of a repeated wafer feature act like extra noisy frames of it.
    mode='dot' (ablation): ordinary query/key attention. In our training it collapsed to the same map
      for every query, i.e. a global summary and not pattern matching."""

    def __init__(self, nf=64, r=16, d=64, heads=4, p=4, mode='sim'):
        super().__init__()
        self.p, self.h, self.d, self.mode = p, heads, d, mode
        self.reduce = nn.Conv2d(nf, r, 1)
        self.embed = nn.Conv2d(r * p * p, d, 1)
        self.norm = nn.LayerNorm(d)
        if mode == 'sim':
            self.zv = nn.Linear(d, 2 * d)
            self.logt = nn.Parameter(torch.full((heads,), 2.3))
        else:
            self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Conv2d(d, r * p * p, 1)
        self.expand = nn.Conv2d(r, nf, 1)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def attention(self, s):
        B, N, D = s.shape
        k = 2 if self.mode == 'sim' else 3
        z = (self.zv if k == 2 else self.qkv)(s).reshape(B, N, k, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        if k == 2:
            q = z[0] / (z[0].square().sum(-1, keepdim=True) + 1e-6).sqrt()
            a = (q @ q.transpose(-2, -1)) * self.logt.clamp(0, 4.6).exp().view(1, -1, 1, 1)
        else:
            a = (z[0] @ z[1].transpose(-2, -1)) * (D // self.h) ** -0.5
        return a.softmax(-1), z[-1]

    def forward(self, x):
        t = self.embed(F.pixel_unshuffle(self.reduce(x), self.p))
        B, D, H, W = t.shape
        a, v = self.attention(self.norm(t.flatten(2).transpose(1, 2)))
        s = (a @ v).transpose(1, 2).reshape(B, H * W, D)
        t = t + s.transpose(1, 2).reshape(B, D, H, W)
        return x + self.expand(F.pixel_shuffle(self.proj(t), self.p))


class RestorationNetV3(RestorationNetV2):
    def __init__(self, nf=64, nb=8, rc_after=(3, 7), mode='sim'):
        super().__init__(nf, nb)
        self.rc_after = tuple(rc_after)
        self.rc = nn.ModuleList([RepetitionContext(nf, mode=mode) for _ in rc_after])
        self.unc = nn.Sequential(nn.Conv2d(nf, 16, 3, padding=1), nn.ReLU(inplace=True),
                                 nn.Conv2d(16, 4, 3, padding=1), nn.PixelShuffle(2))
        nn.init.zeros_(self.unc[2].weight)
        nn.init.constant_(self.unc[2].bias, -3.5)

    def forward(self, x, return_unc=False):
        f = self.head(x)
        b, j = f, 0
        for i, blk in enumerate(self.body):
            b = blk(b)
            if i in self.rc_after:
                b = self.rc[j](b)
                j += 1
        f = f + self.body_conv(b)
        y = torch.sigmoid(self.tail(self.upsample(f)))
        if not return_unc:
            return y
        # detach: the head learns to predict the error without being able to change the image
        return y, self.unc(f.detach()).clamp(-7, 1)


def normalize(x):
    return (x - NOISY_MEAN) / NOISY_STD


def load(kind, path, device="cpu"):
    c = torch.load(path, map_location=device, weights_only=True)
    c = c.get("model_state_dict", c)
    m = RestorationNetV2() if kind == "v2" else RestorationNetV3(mode='dot' if 'rc.0.qkv.weight' in c else 'sim')
    m.load_state_dict(c, strict=True)
    return m.to(device).eval()
