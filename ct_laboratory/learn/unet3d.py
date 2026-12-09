"""Pixel-domain 3D U-Net denoiser for EDM, with optional side inputs at every resolution level.

Non-compressive by construction: skip connections at every level, >= `channels[0]` channels at full resolution, and the EDM
c_skip path around the network.  Side inputs (e.g. frozen MAISI encoder / decoder / latent-U-Net features) enter each level
through ZERO-initialised 1x1x1 projections, so at initialisation the network is exactly the plain U-Net and the side
information can only be used where it lowers the loss.
"""
import math, torch, torch.nn as nn, torch.nn.functional as F


def _gn(c): return nn.GroupNorm(min(32, c // 4), c)


def zero(m):
    for p in m.parameters(): nn.init.zeros_(p)
    return m


class FourierEmb(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.register_buffer("f", torch.randn(dim // 2) * 16)

    def forward(self, c): a = c[:, None] * self.f[None] * 2 * math.pi; return torch.cat([a.cos(), a.sin()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv3d(cin, cout, 3, padding=1); self.film = nn.Linear(emb, 2 * cout)
        self.n2, self.c2 = _gn(cout), zero(nn.Conv3d(cout, cout, 3, padding=1)); self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv3d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x))); s, b = self.film(e)[:, :, None, None, None].chunk(2, 1)
        h = self.c2(self.drop(F.silu(self.n2(h) * (1 + s) + b))); return self.skip(x) + h


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__(); self.n, self.qkv, self.o, self.h = _gn(c), nn.Conv3d(c, 3 * c, 1), zero(nn.Conv3d(c, c, 1)), heads

    def forward(self, x):
        B, C = x.shape[:2]; q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.h, C // self.h, -1).unbind(1)
        y = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2)).transpose(-1, -2)
        return x + self.o(y.reshape(x.shape))


class UNet3D(nn.Module):
    """F(x_in, c_noise, side) -> residual.  channels per level (level l has spatial size patch / 2^l).
    side_channels: {level: n_channels} of the side features; side features are given as {level: tensor [B, n, ...]}."""

    def __init__(self, in_ch=1, out_ch=1, channels=(32, 64, 128, 192, 256, 256), blocks=2, attn_levels=(4, 5), emb=256, dropout=0.0, side_channels=None):
        super().__init__(); L = len(channels); self.L = L
        self.emb = nn.Sequential(FourierEmb(emb), nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cin = nn.Conv3d(in_ch, channels[0], 3, padding=1); self.down, self.up, self.pool, self.ups = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        side_channels = {int(k): int(v) for k, v in (side_channels or {}).items()}
        self.side_in = nn.ModuleDict({str(l): zero(nn.Conv3d(n, channels[l], 1)) for l, n in side_channels.items()})
        self.side_out = nn.ModuleDict({str(l): zero(nn.Conv3d(n, channels[l], 1)) for l, n in side_channels.items()})
        c = channels[0]; skips = []
        for l in range(L):
            blk = nn.ModuleList()
            for _ in range(blocks): blk.append(ResBlock(c, channels[l], emb, dropout)); c = channels[l]
            if l in attn_levels: blk.append(Attn(c))
            self.down.append(blk); skips.append(c)
            self.pool.append(nn.Conv3d(c, channels[l + 1], 3, stride=2, padding=1) if l < L - 1 else nn.Identity()); c = channels[l + 1] if l < L - 1 else c
        self.mid = nn.ModuleList([ResBlock(c, c, emb), Attn(c), ResBlock(c, c, emb)])
        for l in reversed(range(L)):
            blk = nn.ModuleList([ResBlock(c + skips[l], channels[l], emb, dropout)] + [ResBlock(channels[l], channels[l], emb, dropout) for _ in range(blocks - 1)])
            if l in attn_levels: blk.append(Attn(channels[l]))
            self.up.append(blk); c = channels[l]
            self.ups.append(nn.Conv3d(c, channels[l - 1], 3, padding=1) if l > 0 else nn.Identity()); c = channels[l - 1] if l > 0 else c
        self.out = nn.Sequential(_gn(c), nn.SiLU(), zero(nn.Conv3d(c, out_ch, 3, padding=1)))

    def _run(self, blk, h, e):
        for m in blk: h = m(h, e) if isinstance(m, ResBlock) else m(h)
        return h

    def forward(self, x, c_noise, side=None):
        side = side or {}; e = self.emb(c_noise); h = self.cin(x); skips = []
        for l in range(self.L):
            if str(l) in self.side_in and l in side: h = h + self.side_in[str(l)](side[l].to(h.dtype))
            h = self._run(self.down[l], h, e); skips.append(h); h = self.pool[l](h)
        for m in self.mid: h = m(h, e) if isinstance(m, ResBlock) else m(h)
        for i, l in enumerate(reversed(range(self.L))):
            h = self._run(self.up[i], torch.cat([h, skips[l]], 1), e)
            if str(l) in self.side_out and l in side: h = h + self.side_out[str(l)](side[l].to(h.dtype))
            if l > 0: h = self.ups[i](F.interpolate(h, scale_factor=2, mode="nearest"))
        return self.out(h)
