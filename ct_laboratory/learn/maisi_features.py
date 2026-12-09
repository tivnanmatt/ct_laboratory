"""Frozen MAISI v2 branch as side information for a pixel-domain denoiser.

For a noisy patch x (u = HU / 1000 units, [B, 1, P, P, P], pipeline orientation, P a multiple of 32) and its noise level sigma:
    z      = E(x)                              MAISI encoder applied naively to the noisy patch (it was trained on clean CT)
    t      = t_of_sigma(1000 sigma)            matched rectified-flow time (table from phase 1, or s / (1 + s), s = k sigma)
    z0hat  = (1 - t) z + t v((1 - t) z, t)     one-step latent x0 estimate
    xhat   = D(z0hat)                          decoded MAISI estimate
Features returned per corrector level l (spatial P / 2^l), each RMS-normalised per sample:
    l0  enc block 2 (64) | dec block 8 (64) | xhat (1)
    l1  enc block 5 (128) | dec block 5 (128)
    l2  enc block 8 (256) | z (4) | dec block 2 (256) | z0hat (4) | U-Net up 3 (64) | U-Net up 2 (128)
    l3  U-Net up 1 (256)     l4  U-Net up 0 (512)     l5  U-Net middle (512)
`groups` selects any of "decoded", "enc", "dec", "unet" (ablations).  The branch is frozen (stage 1); `trainable` is reserved for stage 2 (LoRA).
"""
import json, math, numpy as np, torch
from ..pipeline.maisi import MAISIPrior

CH = {"decoded": {0: 1}, "enc": {0: 64, 1: 128, 2: 256 + 4}, "dec": {0: 64, 1: 128, 2: 256 + 4}, "unet": {2: 64 + 128, 3: 256, 4: 512, 5: 512}}


def side_channels(groups):
    out = {}
    for g in groups:
        for l, c in CH[g].items(): out[l] = out.get(l, 0) + c
    return out


class TOfSigma:
    """sigma_HU -> t.  table: list of [sigma_HU, t] (log-log interpolation, s/(1+s) extrapolation), else t = s / (1 + s), s = k sigma_u."""

    def __init__(self, table=None, k=1.0):
        self.k = float(k); self.tab = None
        if table:
            if isinstance(table, str): table = json.load(open(table))
            a = np.array(sorted(table), dtype=np.float64); self.ls = np.log(a[:, 0]); self.lo = np.log(a[:, 1] / (1 - a[:, 1])); self.tab = True

    def __call__(self, sigma_hu):
        s = np.asarray(sigma_hu, dtype=np.float64)
        if self.tab is None: r = self.k * s / 1000.0; t = r / (1 + r)
        else:
            x = np.log(s); sl = (self.lo[-1] - self.lo[0]) / max(self.ls[-1] - self.ls[0], 1e-9)          # log-odds linear in log sigma beyond the table
            lo = np.where(x < self.ls[0], self.lo[0] + sl * (x - self.ls[0]), np.where(x > self.ls[-1], self.lo[-1] + sl * (x - self.ls[-1]), np.interp(x, self.ls, self.lo)))
            t = 1 / (1 + np.exp(-lo))
        return np.clip(t, 0.002, 0.999)


class MAISIFeatures(torch.nn.Module):
    def __init__(self, weights_dir, groups=("decoded", "enc", "dec", "unet"), t_table=None, t_k=1.0, device="cuda"):
        super().__init__(); self.groups = tuple(groups); self.t_of = TOfSigma(t_table, t_k)
        pr = MAISIPrior(weights_dir, 128, device=device); self.ae, self.unet, self.sf = pr.ae, pr.unet, pr.sf; self.incl_mod = pr.incl_mod; self._h = {}
        for p in list(self.ae.parameters()) + list(self.unet.parameters()): p.requires_grad_(False)
        hook = lambda name: (lambda m, i, o: self._h.__setitem__(name, o if torch.is_tensor(o) else o[0]))
        for i in (2, 5, 8): self.ae.encoder.blocks[i].register_forward_hook(hook(f"enc{i}")); self.ae.decoder.blocks[i].register_forward_hook(hook(f"dec{i}"))
        for i in range(4): self.unet.up_blocks[i].register_forward_hook(hook(f"up{i}"))
        self.unet.middle_block.register_forward_hook(hook("mid"))

    @staticmethod
    def _rms(f): f = f.float(); return f / (f.pow(2).mean(dim=tuple(range(1, f.dim())), keepdim=True) + 1e-6).sqrt()

    @torch.no_grad()
    def forward(self, x, sigma):
        B = x.shape[0]; dev = x.device; self._h.clear()
        p = ((x.flip(3) + 1) / 2).clamp(-1, 2)                                           # MAISI prior units (0, 1), axis 1 flipped
        t = torch.as_tensor(self.t_of((sigma.detach().float() * 1000).cpu().numpy()), device=dev, dtype=torch.float32).view(-1, 1, 1, 1, 1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            mu, _ = self.ae.encode(p); z = mu.float() * self.sf; zt = (1 - t) * z
            kw = dict(x=zt, timesteps=t.view(-1) * 1000, spacing_tensor=torch.tensor([[75.0, 75.0, 150.0]], device=dev).half().expand(B, 3))
            if self.incl_mod: kw["class_labels"] = torch.ones(B, dtype=torch.long, device=dev)
            v = self.unet(**kw).float(); z0 = zt + t * v
            xh = self.ae.decode(z0 / self.sf).float()
        H = self._h; fl = lambda a: a.flip(3)                                             # back to pipeline orientation
        self.last_xhat = fl(xh * 2 - 1)                                                   # naive MAISI estimate, u units (baseline)
        out = {}
        def add(l, f): out.setdefault(l, []).append(self._rms(fl(f)))
        if "decoded" in self.groups: add(0, xh * 2 - 1)
        if "enc" in self.groups: add(0, H["enc2"]); add(1, H["enc5"]); add(2, H["enc8"]); add(2, z)
        if "dec" in self.groups: add(0, H["dec8"]); add(1, H["dec5"]); add(2, H["dec2"]); add(2, z0)
        if "unet" in self.groups: add(2, H["up3"]); add(2, H["up2"]); add(3, H["up1"]); add(4, H["up0"]); add(5, H["mid"])
        self._h.clear(); return {l: torch.cat(v, 1) for l, v in out.items()}
