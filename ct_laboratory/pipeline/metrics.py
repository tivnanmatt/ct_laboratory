"""Metrics: deterministic ConditionalRandomVariables of (reference image, reconstruction, labels); one class per metric.

`sample(given)` takes dict(image HU [X, Y, Z], reference HU [X, Y, Z] or None, spacing_mm, labels) and returns a dict of numbers.
A metric with `on_reference = True` is also evaluated on the reference image itself (arm "reference").
Windowed metrics clip both images to `window_hu` and scale them to (0, 1) first.
"""
import math, os, torch, torch.nn.functional as F
from .core import Deterministic


def _windowed(given, window_hu):
    lo, hi = window_hu
    return [((given[k].float().clamp(lo, hi) - lo) / (hi - lo)) for k in ("image", "reference")]


class _Windowed(Deterministic):
    on_reference = False

    def __init__(self, window_hu=(-1350.0, 150.0), name=None):
        super().__init__(); self.window = tuple(float(v) for v in window_hu); self.name = name or type(self).__name__.lower()


class RMSE(_Windowed):
    """Root-mean-square error in HU after clipping both images to the window (whole volume)."""
    def sample(self, given):
        a, b = _windowed(given, self.window); return {"rmse_hu": (self.window[1] - self.window[0]) * ((a - b) ** 2).mean().sqrt().item()}


class PSNR(_Windowed):
    """Peak signal-to-noise ratio in dB of the windowed (0, 1) images, peak = 1 (whole volume)."""
    def sample(self, given):
        a, b = _windowed(given, self.window); return {"psnr_db": -20 * math.log10(((a - b) ** 2).mean().sqrt().item())}


class SSIM(_Windowed):
    """Structural similarity (Wang 2004): 2-D per axial slice, 11 px Gaussian window sigma 1.5, K1 0.01, K2 0.03, data range 1; mean over slices."""
    def sample(self, given):
        a, b = _windowed(given, self.window); g = torch.exp(-(torch.arange(11, dtype=torch.float32) - 5) ** 2 / (2 * 1.5 ** 2)); g = g / g.sum(); win = (g[:, None] * g[None, :])[None, None].to(a.device)
        c1, c2 = 0.01 ** 2, 0.03 ** 2; out = []
        for k in range(0, a.shape[2], 16):
            u = a[..., k:k + 16].permute(2, 0, 1)[:, None]; v = b[..., k:k + 16].permute(2, 0, 1)[:, None]
            mu, mv = F.conv2d(u, win), F.conv2d(v, win); vu = F.conv2d(u * u, win) - mu ** 2; vv = F.conv2d(v * v, win) - mv ** 2; cuv = F.conv2d(u * v, win) - mu * mv
            out.append((((2 * mu * mv + c1) * (2 * cuv + c2)) / ((mu ** 2 + mv ** 2 + c1) * (vu + vv + c2))).mean(dim=(1, 2, 3)))
        return {"ssim": torch.cat(out).mean().item()}


class LPIPS(_Windowed):
    """Learned perceptual image patch similarity (AlexNet, v0.1): per axial slice, windowed image scaled to [-1, 1] on 3 channels; mean over slices."""
    def sample(self, given):
        if not hasattr(self, "_net"):
            import lpips; object.__setattr__(self, "_net", lpips.LPIPS(net="alex", verbose=False).to(given["image"].device).eval())
        a, b = _windowed(given, self.window); out = []
        with torch.no_grad():
            for k in range(0, a.shape[2], 16):
                u = a[..., k:k + 16].permute(2, 0, 1)[:, None]; v = b[..., k:k + 16].permute(2, 0, 1)[:, None]
                out.append(self._net((2 * u - 1).expand(-1, 3, -1, -1), (2 * v - 1).expand(-1, 3, -1, -1)).flatten())
        return {"lpips": torch.cat(out).mean().item()}


class CTCLIPZeroShot(Deterministic):
    """CT-CLIP zero-shot probability of each of the 18 CT-RATE findings (see ctclip.py).  Evaluated on the reference image too.

    The checkpoint is read from <inputs_dir>/<checkpoint>; if absent it is downloaded once from the CT-RATE repository (needs HF_TOKEN).
    """
    on_reference = True

    def __init__(self, checkpoint="CT-CLIP_v2.pt", inputs_dir="/app/inputs", name="ctclip"):
        super().__init__(); self.path = os.path.join(inputs_dir, checkpoint); self.name = name

    def precompute(self, log=print):
        if not os.path.exists(self.path):
            from huggingface_hub import hf_hub_download; import shutil
            f = hf_hub_download("ibrahimhamamci/CT-RATE", "models/CT-CLIP-Related/CT-CLIP_v2.pt", repo_type="dataset"); os.makedirs(os.path.dirname(self.path), exist_ok=True); shutil.copy(f, self.path); log(f"CT-CLIP checkpoint -> {self.path}")

    def sample(self, given):
        from . import ctclip
        if not hasattr(self, "_model"):
            self.precompute(); object.__setattr__(self, "_model", ctclip.load_model(str(given["image"].device), self.path))
        hu = given["image"]
        if given.get("reference") is not None: hu = hu.clamp(-32768, 32767).round()                 # reconstructions are read as stored (16-bit HU); the reference image is read as is
        hu = hu.cpu().numpy().astype("float32")
        return {"probability": ctclip.predict(hu, tuple(given["spacing_mm"]), model=self._model)["probabilities"]}
