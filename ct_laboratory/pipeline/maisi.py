"""NVIDIA MAISI v2 (rflow-ct) latent prior for generative reconstruction: tiled encode / decode / decoder VJP and the velocity network.

Code: NV-Generate-CTMR (Apache 2.0), cloned into the image at /opt/NV-Generate-CTMR (env MAISI_REPO).
Weights: Hugging Face nvidia/NV-Generate-CT (NVIDIA licence, LICENSE.weights in the repo: non-commercial research use);
they are NOT in the image, `precompute` downloads them to <inputs_dir>/<weights_dir>.

Image convention of the prior: [512, 512, nz_prior] in (0, 1) = (HU + 1000) / 2000, axis 1 flipped relative to the pipeline grid,
0.75 x 0.75 x 1.5 mm.  The pipeline volume is padded in z (edge slices, or a prior image) to a multiple of 64 slices.
"""
import os, sys, math, torch

REPO_ID = "nvidia/NV-Generate-CT"
FILES = ("models/autoencoder_v1.pt", "models/diff_unet_3d_rflow-ct.pt")
LW = (32, 32, 32); LS = (24, 24, 32)            # latent window / stride (4x downsampled image)


def _starts(n, w, s):
    v = list(range(0, n - w + 1, s)); return v if v[-1] == n - w else v + [n - w]


def _tent(w, dev):
    t = torch.arange(w, device=dev, dtype=torch.float32); return (torch.minimum(t + 1, w - t) / (w / 2)).clamp(0.05, 1)


def prior_nz(nz): return max(128, 64 * math.ceil(nz / 64))


def download(weights_dir, log=print):
    from huggingface_hub import hf_hub_download
    os.makedirs(weights_dir, exist_ok=True)
    for f in FILES:
        if not os.path.exists(os.path.join(weights_dir, f)): log("MAISI: downloading", f); hf_hub_download(REPO_ID, f, local_dir=weights_dir)


class MAISIPrior:
    def __init__(self, weights_dir, nz, repo=None, device="cuda"):
        repo = repo or os.environ.get("MAISI_REPO", "/opt/NV-Generate-CTMR")
        if repo not in sys.path: sys.path.insert(0, repo)
        from scripts.diff_model_setting import load_config as _lc
        from scripts.utils import define_instance
        a = _lc(f"{repo}/configs/environment_maisi_diff_model_rflow-ct.json", f"{repo}/configs/config_maisi_diff_model_rflow-ct.json", f"{repo}/configs/config_network_rflow.json")
        s = self; s.dev = device; s.nzp = prior_nz(nz); s.nx = 512
        s.ae = define_instance(a, "autoencoder_def").to(device).eval()
        ck = torch.load(os.path.join(weights_dir, FILES[0]), map_location=device); s.ae.load_state_dict(ck.get("unet_state_dict", ck)); del ck
        s.unet = define_instance(a, "diffusion_unet_def").to(device).eval()
        ck = torch.load(os.path.join(weights_dir, FILES[1]), map_location=device, weights_only=False); s.unet.load_state_dict(ck["unet_state_dict"], strict=False); s.sf = float(ck["scale_factor"]); del ck
        for p in list(s.ae.parameters()) + list(s.unet.parameters()): p.requires_grad_(False)
        s.sched = define_instance(a, "noise_scheduler"); s.spacing = torch.tensor([[0.75, 0.75, 1.5]], device=device).half() * 1e2
        s.mod = torch.ones(1, dtype=torch.long, device=device); s.zshape = (1, 4, 128, 128, s.nzp // 4)
        s.incl_mod = s.unet.num_class_embeds is not None; assert not s.unet.include_top_region_index_input
        s._wl = [(i, j, k) for i in _starts(128, LW[0], LS[0]) for j in _starts(128, LW[1], LS[1]) for k in _starts(s.nzp // 4, LW[2], LS[2])]

    def release(self):
        del self.ae, self.unet; torch.cuda.empty_cache()

    def timesteps(self, n):
        self.sched.set_timesteps(num_inference_steps=n, input_img_size_numel=128 * 128 * (self.nzp // 4)); t = self.sched.timesteps.float(); return torch.cat([t, torch.zeros(1)])

    def velocity(self, z, t):
        kw = dict(x=z, timesteps=torch.tensor([float(t)], device=self.dev), spacing_tensor=self.spacing)
        if self.incl_mod: kw["class_labels"] = self.mod
        with torch.amp.autocast("cuda"): return self.unet(**kw).float()

    def _w(self, f):
        t = [_tent(w * f, self.dev) for w in LW]; return t[0][:, None, None] * t[1][None, :, None] * t[2][None, None, :]

    @torch.no_grad()
    def decode(self, z):
        out = torch.zeros((512, 512, self.nzp), device=self.dev); wsum = torch.zeros_like(out); w = self._w(4)
        for i, j, k in self._wl:
            with torch.amp.autocast("cuda"): p = self.ae.decode(z[:, :, i:i + LW[0], j:j + LW[1], k:k + LW[2]] / self.sf).float()[0, 0]
            sl = (slice(4 * i, 4 * (i + LW[0])), slice(4 * j, 4 * (j + LW[1])), slice(4 * k, 4 * (k + LW[2]))); out[sl] += p * w; wsum[sl] += w
        return out / wsum

    def decode_vjp(self, z, g):
        """Gradient w.r.t. z of <decode(z), g>, window by window (exact VJP of the blended tiled decoder)."""
        w = self._w(4); wsum = torch.zeros((512, 512, self.nzp), device=self.dev); gz = torch.zeros_like(z)
        for i, j, k in self._wl: wsum[4 * i:4 * (i + LW[0]), 4 * j:4 * (j + LW[1]), 4 * k:4 * (k + LW[2])] += w
        gn = g / wsum
        with torch.enable_grad():
            for i, j, k in self._wl:
                zp = z[:, :, i:i + LW[0], j:j + LW[1], k:k + LW[2]].detach().clone().requires_grad_(True)
                with torch.amp.autocast("cuda"): p = self.ae.decode(zp / self.sf).float()[0, 0]
                (p * w * gn[4 * i:4 * (i + LW[0]), 4 * j:4 * (j + LW[1]), 4 * k:4 * (k + LW[2])]).sum().backward(); gz[:, :, i:i + LW[0], j:j + LW[1], k:k + LW[2]] += zp.grad
        return gz

    @torch.no_grad()
    def encode(self, img):
        out = torch.zeros(self.zshape, device=self.dev); wsum = torch.zeros(self.zshape[2:], device=self.dev); w = self._w(1)
        for i, j, k in self._wl:
            with torch.amp.autocast("cuda"): mu, _ = self.ae.encode(img[None, None, 4 * i:4 * (i + LW[0]), 4 * j:4 * (j + LW[1]), 4 * k:4 * (k + LW[2])])
            sl = (slice(i, i + LW[0]), slice(j, j + LW[1]), slice(k, k + LW[2])); out[(0, slice(None)) + sl] += mu.float()[0] * w; wsum[sl] += w
        return out / wsum * self.sf

    def to_prior(self, hu, fill=None):
        """HU [512, 512, nz] (pipeline grid) -> prior image [512, 512, nzp]; slices beyond nz from `fill` (a prior image) or edge-replicated."""
        x = ((hu.flip(1) + 1000) / 2000).clamp(0, 1); nz = x.shape[2]
        tail = fill[:, :, nz:] if fill is not None else x[:, :, -1:].expand(-1, -1, self.nzp - nz); return torch.cat([x, tail], 2)

    @staticmethod
    def from_prior(img, nz): return (img[:, :, :nz] * 2000 - 1000).flip(1)
