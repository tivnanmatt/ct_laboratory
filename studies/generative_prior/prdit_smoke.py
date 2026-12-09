"""Smoke tests: TF-PRDiT (pixel-domain 3D DiT prior, LIDC 128^3) with the ct_laboratory 20-source static ring.

Small problem on purpose: one CT-RATE case resampled to 128^3 isotropic voxels (`vox` mm), the same uniform ring with the
scan plan scaled to the voxel (window ~30 mm, step ~10 mm), Poisson + electronic noise at 16 mAs per rotation.
The measurement is simulated on the same grid as the reconstruction (inverse crime; fine for a smoke test).

Prior wrapper.  PRDiT is a cosine VP model x_t = cos(a) u0 + sin(a) eps, a = t / 1000 * pi / 2, that outputs (eps, u0).
u = ((HU + off) / 2500 - 0.202013) / 0.200640 (stored CT clipped to [0, 2500], then the training-set mean / std), so one unit = UNIT = 501.6 HU.
So y = u0 + s eps with s = tan(a) is denoised by feeding cos(a) y at t = 2000 atan(s) / pi:  D(y, sigma_HU) with s = sigma_HU / UNIT.

Stages (python prdit_smoke.py <stage> [--k v ...]):
  prep      truth volume (CT-RATE case) at vox mm, 128^3, plus the noisy measurement; saved to <out>/truth_<vox>.pt
  orient    which axis order / flips / voxel size the prior expects: denoising RMSE at 50/100/200 HU per candidate
  uncond    one unconditional sample (orientation / HU-offset sanity), PNG
  denoise   denoising table: prior vs best Gaussian at 10..400 HU
  recon     reconstructions: pls (beta sweep), tf (their guided sampler, our operator), dds (denoise -> CG -> renoise), dps
"""
import argparse, json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F

MU_W = 0.02
G_MEAN, G_STD = 0.202013, 0.200640
UNIT = 2500.0 * G_STD                       # HU per model unit
U_LO, U_HI = -G_MEAN / G_STD, (1.0 - G_MEAN) / G_STD


# ----------------------------------------------------------------------------------------------------------------- prior
class PRDiT:
    def __init__(self, repo, ckpt, name="DiT-B/12/12", off=1024.0, perm=(2, 1, 0), flip=(), t_switch=500.0, device="cuda"):
        sys.path.insert(0, repo)
        from models import DiT_models
        from utils.download import find_model
        m = DiT_models[name](input_size=128, in_channels=1, num_classes=1, learn_sigma=True, flash_attn=False).to(device)
        m.load_state_dict(find_model(ckpt)); m.eval(); [p.requires_grad_(False) for p in m.parameters()]
        self.m, self.off, self.perm, self.flip, self.dev, self.t_switch = m, off, tuple(perm), tuple(flip), device, t_switch

    # model forward with gradients through both paths (the repo wraps the frozen coarse path in no_grad)
    def raw(self, xt, t):
        m = self.m; cc, cf = m.t_embedder(t); patches, co = m.coarse(xt, cc, return_patches=True)
        out = m.unpatchify_3d(co + m.fine(patches, cf)); eps, u0 = out[:, :1], out[:, 1:]
        # at low noise the clean image implied by the noise head is better than the image head (35 vs 50 HU at 50 HU noise)
        tt = float(t.flatten()[0]); a = tt / 1000 * math.pi / 2
        if tt < self.t_switch: u0 = (xt - math.sin(a) * eps) / math.cos(a)
        return eps, u0

    # HU volume [X, Y, Z] <-> model tensor [1, 1, D, H, W]
    def to_u(self, hu):
        v = ((hu + self.off) / 2500.0 - G_MEAN) / G_STD; v = v.permute(*self.perm)
        return (v.flip(self.flip) if self.flip else v)[None, None]

    def from_u(self, u):
        v = u[0, 0]; v = v.flip(self.flip) if self.flip else v; inv = [self.perm.index(i) for i in range(3)]
        return (v.permute(*inv) * G_STD + G_MEAN) * 2500.0 - self.off

    def grad_hu_to_u(self, g):
        """chain rule for a gradient w.r.t. the HU volume [X, Y, Z] -> w.r.t. the model tensor (d HU / d u = UNIT)"""
        v = g.permute(*self.perm); return (UNIT * (v.flip(self.flip) if self.flip else v))[None, None]

    def grad_u_to_hu(self, g):
        """chain rule for a gradient w.r.t. the model tensor -> w.r.t. the HU volume [X, Y, Z] (d u / d HU = 1 / UNIT)"""
        v = g[0, 0]; v = v.flip(self.flip) if self.flip else v; inv = [self.perm.index(i) for i in range(3)]
        return v.permute(*inv) / UNIT

    def t_of_s(self, s): return 2000.0 * math.atan(s) / math.pi

    def denoise_u(self, y, s):
        """y = u0 + s eps (model space) -> u0_hat"""
        a = math.atan(s); t = torch.full((y.shape[0],), 2000.0 * a / math.pi, device=y.device)
        eps, u0 = self.raw(math.cos(a) * y, t); return u0

    def denoise_hu(self, hu, sigma_hu):
        with torch.no_grad(): return self.from_u(self.denoise_u(self.to_u(hu), sigma_hu / UNIT))


# ------------------------------------------------------------------------------------------------------------ problem
def scan_for(vox): return dict(dz=vox, win_slices=int(round(30.0 / vox)), step_slices=max(1, int(round(10.0 / vox))))


def load_truth(case, vox, n=128, device="cuda"):
    from ct_laboratory.pipeline.image_datasets import CTRate
    d = CTRate(split="valid", fov_mm=500.0, slice_mm=1.5, keep_downloads=True, inputs_dir=os.environ.get("INPUTS", "/app/inputs")).get(case, device=device)
    x, sp = d["image"], d["spacing_mm"]
    size = [int(round(x.shape[i] * sp[i] / vox)) for i in range(3)]
    x = F.interpolate(x[None, None], size=size, mode="trilinear", align_corners=False)[0, 0]
    out = torch.full((n, n, n), -1024.0, device=device)
    sl_src, sl_dst = [], []
    for i in range(3):
        a = min(n, x.shape[i]); s0 = (x.shape[i] - a) // 2; d0 = (n - a) // 2; sl_src.append(slice(s0, s0 + a)); sl_dst.append(slice(d0, d0 + a))
    out[tuple(sl_dst)] = x[tuple(sl_src)]
    return out.clamp(-1024.0, 1476.0)


class Problem:
    """Operator, mask, measurement and baselines for one truth volume."""

    def __init__(self, truth, vox, n_source=20, mAs=16.0, seed=0, ring=None):
        from ct_laboratory.pipeline.simulators import StaticCTPoisson
        from ct_laboratory.pipeline.reconstructors import PLSPCG
        self.truth, self.vox, n = truth, vox, truth.shape[0]; scan = scan_for(vox)
        sim = StaticCTPoisson(n_source=n_source, mAs_per_rotation=[mAs], scan=scan, ring=ring)
        self.y = sim.sample(dict(image=truth, spacing_mm=[vox, vox, vox]), 0, seed=seed); self.i0 = sim.i0(0)
        self.pls = PLSPCG(iters=200, beta=1.0, preconditioner="jacobi", nx=n, dx=vox, n_source=n_source, scan=scan, ring=ring); self.pls.prepare(n)
        _, self.op, self.m, _ = self.pls._op
        self.Ab = self.op.fwd(MU_W * self.m)                         # A of the water offset
        self.ytil = self.y - self.Ab                                   # so that ytil ~ (MU_W / 1000) A HU
        self.k = MU_W / 1000.0
        self.sy2 = (torch.exp(self.y).mean() / self.i0).item()        # mean line-integral variance

    def A(self, hu): return self.k * self.op.fwd(hu * self.m)
    def AT(self, r): return self.k * self.op.back(r) * self.m

    def pls_recon(self, beta, iters=200):
        self.pls.beta = float(beta); self.pls.iters = int(iters); self.pls.prepare(self.truth.shape[0]); _, self.op, self.m, _ = self.pls._op
        return self.pls.sample(self.y)

    def cg(self, x0, lam, iters):
        """argmin 1/2 ||A x - ytil||^2 + lam/2 ||x - x0||^2 (HU), CG warm-started at x0; lam = 0 -> plain CG on the data term"""
        H = lambda v: self.AT(self.A(v)) + lam * v * self.m
        x = x0.clone(); r = (self.AT(self.ytil) + lam * x0 * self.m) - H(x); p = r.clone(); rr = (r * r).sum()
        for _ in range(iters):
            Hp = H(p); al = rr / (p * Hp).sum().clamp_min(1e-30); x = x + al * p; r = r - al * Hp; rn = (r * r).sum(); p = r + (rn / rr) * p; rr = rn
        return x

    def solve(self, x0, lam=0.0, beta=0.0, iters=10, xc=None):
        """The study's PLS-PCG inner solver (HU units): argmin 1/2 ||A x - ytil||^2 + beta/2 x^T L x + lam/2 ||x - xc||^2,
        Jacobi preconditioner diag(A^T A + beta L + lam), warm start x0 (xc defaults to x0).  beta is PLSPCG's beta (same units)."""
        from ct_laboratory.pipeline.reconstructors import _lap, _lap_diag
        if xc is None: xc = x0
        if not hasattr(self, "_ata1"): self._ata1 = self.op.back(self.op.fwd(self.m.clone())) * self.m
        k2 = self.k ** 2; m = self.m
        H = lambda v: self.AT(self.A(v)) + k2 * beta * _lap(v * m, 1.0) * m + lam * v * m
        dg = (k2 * (self._ata1 + beta * _lap_diag(m.shape, 1.0, m.device)) + lam).clamp_min(1e-30); Pc = lambda r: r * m / dg
        x = x0 * m; r = (self.AT(self.ytil) + lam * xc * m) - H(x); z = Pc(r); p = z.clone(); rz = (r * z).sum()
        for _ in range(int(iters)):
            Hp = H(p); al = rz / (p * Hp).sum().clamp_min(1e-30); x = x + al * p; r = r - al * Hp; z = Pc(r); rzn = (r * z).sum(); p = z + (rzn / rz) * p; rz = rzn
        return x * m + x0 * (1 - m)

    def metrics(self, x):
        lo, hi = -1350.0, 150.0; a = x.clamp(lo, hi); b = self.truth.clamp(lo, hi); body = self.truth > -500
        return dict(rmse_lung=((a - b) ** 2).mean().sqrt().item(), rmse_body=((x - self.truth)[body] ** 2).mean().sqrt().item(),
                    resid=((self.A(x) - self.ytil).norm() / self.ytil.norm()).item())


# -------------------------------------------------------------------------------------------------------------- samplers
def tgrid(steps, t_max=999.0, t_min=0.0):
    return np.linspace(t_max, t_min, steps + 1)


def sample_uncond(pr, steps=100, seed=0, eta=1.0, shape=(1, 1, 128, 128, 128)):
    g = torch.Generator(device=pr.dev).manual_seed(seed); x = torch.randn(shape, device=pr.dev, generator=g); ts = tgrid(steps)
    with torch.no_grad():
        for t, tn in zip(ts[:-1], ts[1:]):
            a, an = t / 1000 * math.pi / 2, tn / 1000 * math.pi / 2
            eps, u0 = pr.raw(x, torch.full((1,), float(t), device=pr.dev)); u0 = u0.clamp(U_LO, U_HI); eps = (x - math.cos(a) * u0) / max(math.sin(a), 1e-6)
            x = ddim(u0, eps, a, an, eta, g)
    return u0


def ddim(u0, eps, a, an, eta, g):
    """VP DDIM step from (u0, eps) at angle a to angle an; eta = 1 is ancestral."""
    if an <= 0: return u0
    sn, s = math.sin(an), math.sin(a); cn = math.cos(an)
    sig = eta * math.sqrt(max(0.0, (sn ** 2 / s ** 2) * (1 - (math.cos(a) ** 2 / cn ** 2)))) if s > 0 else 0.0
    sig = min(sig, sn)
    return cn * u0 + math.sqrt(max(sn ** 2 - sig ** 2, 0.0)) * eps + sig * torch.randn(u0.shape, device=u0.device, generator=g)


def sample_dds(pr, P, steps=50, cg_iters=5, lam_hu=0.0, eta=0.85, t_max=999.0, seed=0, final_cg=0, log=None, pcg=False):
    """Decomposed diffusion sampling (Chung et al. 2024) in pixel space: u0 = D(x_t); x0 <- CG on the data term from u0 (lam_hu > 0: proximal,
    lam = sy2 / lam_hu^2 per HU^2); renoise with DDIM(eta) using eps recomputed from the corrected x0."""
    g = torch.Generator(device=pr.dev).manual_seed(seed); x = torch.randn((1, 1, 128, 128, 128), device=pr.dev, generator=g); ts = tgrid(steps, t_max)
    lam = 0.0 if lam_hu <= 0 else P.sy2 / lam_hu ** 2          # Gaussian prior of std lam_hu HU around the denoised estimate
    hist = []
    with torch.no_grad():
        for i, (t, tn) in enumerate(zip(ts[:-1], ts[1:])):
            a, an = t / 1000 * math.pi / 2, tn / 1000 * math.pi / 2
            eps, u0 = pr.raw(x, torch.full((1,), float(t), device=pr.dev)); u0 = u0.clamp(U_LO, U_HI)
            hu = (P.solve(pr.from_u(u0), lam, 0.0, cg_iters) if pcg else P.cg(pr.from_u(u0), lam, cg_iters)) if cg_iters > 0 else pr.from_u(u0)
            hu = hu.clamp(-1024.0, 1476.0); u0c = pr.to_u(hu)
            eps = (x - math.cos(a) * u0c) / max(math.sin(a), 1e-6) if t < 999.5 else eps
            if log and (i % max(1, steps // 5) == 0 or i == steps - 1): hist.append(dict(step=i, t=float(t), **P.metrics(hu)))
            x = ddim(u0c, eps, a, an, eta, g)
    if final_cg: hu = P.cg(hu, 0.0, final_cg)
    return hu, hist


def sample_flower(pr, P, steps=50, iters=20, c=1.0, nu_min=5.0, beta=0.0, t_max=999.0, seed=0, log=None):
    """Flower (Pierret & Galerne 2025) with the pixel prior, VP form.  Per step: Tweedie estimate x0 = D(x_t) (one network call);
    MAP refinement with the study's PLS-PCG: argmin 1/2 ||A x - y||^2 + beta/2 x^T L x + lam/2 ||x - x0||^2, lam = sy2 / nu_t^2,
    nu_t = max(c * UNIT * sin(a_t), nu_min) HU (error std of the Tweedie estimate, Gaussian-prior bound); re-noise to the next
    time with fresh noise: x_t' = cos(a') u(x) + sin(a') eps."""
    g = torch.Generator(device=pr.dev).manual_seed(seed); x = torch.randn((1, 1, 128, 128, 128), device=pr.dev, generator=g); ts = tgrid(steps, t_max); hist = []
    with torch.no_grad():
        for i, (t, tn) in enumerate(zip(ts[:-1], ts[1:])):
            a, an = t / 1000 * math.pi / 2, tn / 1000 * math.pi / 2
            eps, u0 = pr.raw(x, torch.full((1,), float(t), device=pr.dev)); x0 = pr.from_u(u0.clamp(U_LO, U_HI))
            nu = max(c * UNIT * math.sin(a), nu_min); lam = P.sy2 / nu ** 2
            hu = P.solve(x0, lam, beta, iters).clamp(-1024.0, 1476.0)
            if log and (i % max(1, steps // 5) == 0 or i == steps - 1): hist.append(dict(step=i, t=float(t), nu=nu, **P.metrics(hu)))
            if an > 0: x = math.cos(an) * pr.to_u(hu) + math.sin(an) * torch.randn(x.shape, device=x.device, generator=g)
    return hu, hist


def recon_red(pr, P, iters=30, sd=30.0, nu=30.0, pcg=10, init_it=50, log=None):
    """RED (Romano et al. 2017), fixed-point form with the study's PCG:  x <- argmin 1/2 ||A x - y||^2 + lam/2 ||x - D(x_prev, sd)||^2,
    lam = sy2 / nu^2 (nu = trust in the denoised image, HU).  Fixed point: A^T(Ax - y) + lam (x - D(x)) = 0.  Deterministic."""
    x = P.solve(torch.zeros_like(P.truth), 0.0, 10.0, init_it); lam = P.sy2 / nu ** 2; hist = []
    for k in range(iters):
        xd = pr.denoise_hu(x, sd).clamp(-1024.0, 1476.0)
        x = P.solve(x, lam, 0.0, pcg, xc=xd).clamp(-1024.0, 1476.0)
        if log and (k % max(1, iters // 5) == 0 or k == iters - 1): hist.append(dict(it=k, **P.metrics(x)))
    return x, hist


def recon_reddiff(pr, P, iters=1000, lam=1000.0, lr=10.0, t_max=999.0, t_min=0.0, init_it=50, seed=0, log=None):
    """RED-diff (Mardani et al. 2023): one image mu (HU), Adam on  1/2 ||A mu - y||^2 / sy2  +  lam * w_t * sg[eps_hat(x_t, t) - eps]^T u(mu),
    x_t = cos(a) u(mu) + sin(a) eps, w_t = sigma_t / alpha_t = tan(a), t descending linearly t_max -> t_min; no backprop through the network.
    Initialised at the PLS solution.  Deterministic for a fixed seed."""
    g = torch.Generator(device=pr.dev).manual_seed(seed)
    mu = P.solve(torch.zeros_like(P.truth), 0.0, 10.0, init_it).clone().requires_grad_(True); opt = torch.optim.Adam([mu], lr=lr); hist = []
    ts = np.linspace(t_max, t_min, iters)
    for k, t in enumerate(ts):
        a = float(t) / 1000 * math.pi / 2; w = math.tan(a)
        with torch.no_grad():
            u = pr.to_u(mu.detach()); eps = torch.randn(u.shape, device=u.device, generator=g)
            ehat, _ = pr.raw(math.cos(a) * u + math.sin(a) * eps, torch.full((1,), float(t), device=u.device))
            g_prior = lam * w * pr.grad_u_to_hu(ehat - eps)
            r = P.A(mu.detach()) - P.ytil; g_data = P.AT(r) / P.sy2
        opt.zero_grad(); mu.grad = (g_data + g_prior) * P.m; opt.step()
        with torch.no_grad(): mu.clamp_(-1024.0, 1476.0)
        if log and (k % max(1, iters // 5) == 0 or k == iters - 1): hist.append(dict(it=k, t=float(t), **P.metrics(mu.detach())))
    return mu.detach(), hist


def sample_tf(pr, P, steps=1000, rho=0.7, forward_step=4, noise_weight=0.95, cutoff=20, seed=0):
    """TF-PRDiT `_guided_steps`, unchanged except the projector: residual = A x0 - ytil (our ring), loss = ||residual||,
    gradient w.r.t. the predicted u0 (not through the network), cosine-decayed, added to the predictor step."""
    g = torch.Generator(device=pr.dev).manual_seed(seed); x = torch.randn((1, 1, 128, 128, 128), device=pr.dev, generator=g)
    N = 1000; skip = max(1, N // steps); seq = list(range(0, N, skip)); seq_next = [0] + seq[:-1]; w = math.pi / 2000
    for i, j in zip(reversed(seq), reversed(seq_next)):
        tb = torch.full((1,), float(i), device=pr.dev); h = (j - i) * w; ss = i - j; guide = i > cutoff
        with torch.no_grad(): et, u0 = pr.raw(x, tb)
        grad = None
        if guide:                                            # d ||A x0 - y|| / d u0 = UNIT * A^T r / ||r||  (projector has no autograd)
            r = P.A(pr.from_u(u0)) - P.ytil; grad = pr.grad_hu_to_u(P.AT(r) / r.norm().clamp_min(1e-12))
        bt = i / N * math.pi / 2; f = math.sin(bt) * u0 - math.cos(bt) * et
        with torch.no_grad():
            if (i - forward_step * ss) >= 0 and i != 0:
                xp = x - forward_step * h * f
                if guide: xp = xp - rho * 0.5 * (1 + math.cos((1 - i / N) * math.pi)) * grad
                bc, bp = (i - ss) / N * math.pi / 2, (i - forward_step * ss) / N * math.pi / 2
                al = math.cos(bc) / math.cos(bp); an = math.sqrt(max(1 - al ** 2, 0.0))
                x = al * xp + an * noise_weight * torch.randn(x.shape, device=x.device, generator=g)
            else:
                x = x - h * f
    return pr.from_u(u0.detach()).clamp(-1024.0, 1476.0)


def sample_dps(pr, P, steps=200, zeta=1.0, eta=1.0, seed=0):
    """DPS (Chung et al. 2023): ancestral VP step plus -zeta_i grad_{x_t} ||A D(x_t) - y||_2, zeta_i = zeta / ||residual|| (as in the paper),
    gradient through the full network.  Loss in line-integral units."""
    g = torch.Generator(device=pr.dev).manual_seed(seed); x = torch.randn((1, 1, 128, 128, 128), device=pr.dev, generator=g); ts = tgrid(steps)
    for t, tn in zip(ts[:-1], ts[1:]):
        a, an = t / 1000 * math.pi / 2, tn / 1000 * math.pi / 2
        xg = x.detach().requires_grad_(True); eps, u0 = pr.raw(xg, torch.full((1,), float(t), device=pr.dev))
        with torch.no_grad(): r = P.A(pr.from_u(u0)) - P.ytil; gu = pr.grad_hu_to_u(P.AT(r) / r.norm().clamp_min(1e-12))
        grad = torch.autograd.grad(u0, xg, grad_outputs=gu)[0]           # vector-Jacobian product through the network
        with torch.no_grad():
            u0d = u0.detach().clamp(U_LO, U_HI); epsd = (x - math.cos(a) * u0d) / max(math.sin(a), 1e-6)
            x = ddim(u0d, epsd, a, an, eta, g) - zeta * grad
    return pr.from_u(u0.detach()).clamp(-1024.0, 1476.0)


# ------------------------------------------------------------------------------------------------------------- output
def png(path, vols, titles, vox, lo=-1350, hi=150):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    n = len(vols); fig, ax = plt.subplots(2, n, figsize=(2.6 * n, 5.4))
    ax = np.array(ax).reshape(2, n)
    for k, (v, t) in enumerate(zip(vols, titles)):
        v = v.detach().float().cpu().numpy(); c = v.shape[2] // 2
        ax[0, k].imshow(v[:, :, c].T, cmap="gray", vmin=lo, vmax=hi); ax[1, k].imshow(v[:, v.shape[1] // 2, :].T[::-1], cmap="gray", vmin=lo, vmax=hi)
        ax[0, k].set_title(t, fontsize=8); [a.axis("off") for a in ax[:, k]]
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("stage"); ap.add_argument("--out", default="/app/outputs/prdit")
    ap.add_argument("--repo", default="/app/prdit/TF-PRDiT"); ap.add_argument("--ckpt", default="/app/prdit/TF-PRDiT/pretrained/tf_prdit_lidc.pt")
    ap.add_argument("--case", default="valid_108_a_1"); ap.add_argument("--vox", type=float, default=2.5); ap.add_argument("--off", type=float, default=1024.0)
    ap.add_argument("--perm", default="2,1,0"); ap.add_argument("--flip", default=""); ap.add_argument("--runs", default=""); ap.add_argument("--ring", default="", help="ring overrides, e.g. n_u=8,n_v=8,pitch_u=4,pitch_v=4"); ap.add_argument("--tag", default="")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"
    perm = tuple(int(v) for v in a.perm.split(",")); flip = tuple(int(v) for v in a.flip.split(",")) if a.flip else ()
    log = lambda *m: print(time.strftime("%H:%M:%S"), *m, flush=True)
    tp = os.path.join(a.out, f"truth_{a.vox:g}.pt")
    if a.stage == "prep" or not os.path.exists(tp):
        truth = load_truth(a.case, a.vox, device=dev); torch.save(truth.cpu(), tp); log("truth", tuple(truth.shape), truth.mean().item())
        if a.stage == "prep": return
    truth = torch.load(tp).to(dev)
    analytic = a.stage == "recon" and all(r.split(",")[0] in ("pls", "plsp", "fbp", "fbpish") for r in a.runs.split(";") if r)
    pr = None if analytic else PRDiT(a.repo, a.ckpt, off=a.off, perm=perm, flip=flip, device=dev)

    if a.stage == "orient":
        res = []; g = torch.Generator(device=dev).manual_seed(0); noise = torch.randn(truth.shape, device=dev, generator=g)
        import itertools
        for perm_c in itertools.permutations(range(3)):
            for fl in [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]:
                pr.perm, pr.flip = perm_c, fl; row = dict(perm=perm_c, flip=fl)
                for s in (50, 100, 200):
                    x = pr.denoise_hu(truth + s * noise, s); row[f"rmse{s}"] = ((x - truth).clamp(-1e4, 1e4) ** 2).mean().sqrt().item()
                res.append(row); log(row)
        res.sort(key=lambda r: r["rmse100"]); json.dump(res, open(os.path.join(a.out, f"orient_{a.vox:g}_off{a.off:g}.json"), "w"), indent=1)
        log("best", res[:3])

    if a.stage == "uncond":
        t0 = time.time(); u = sample_uncond(pr, steps=100); hu = pr.from_u(u); log("uncond", time.time() - t0, "s")
        torch.save(hu.cpu(), os.path.join(a.out, "uncond.pt")); png(os.path.join(a.out, "uncond.png"), [truth, hu], ["truth (CT-RATE)", "PRDiT sample"], a.vox)
        h = hu.flatten(); log("uncond HU percentiles 1/10/50/90/99:", [round(torch.quantile(h[::7], q).item()) for q in (.01, .1, .5, .9, .99)])

    if a.stage == "denoise":
        res = []; g = torch.Generator(device=dev).manual_seed(1); noise = torch.randn(truth.shape, device=dev, generator=g)
        P = Problem(truth, a.vox)
        for s in (10, 25, 50, 100, 200, 400):
            y = truth + s * noise; row = dict(sigma=s, input=P.metrics(y)["rmse_lung"])
            for f in (0.5, 0.75, 1.0, 1.5):
                row[f"prdit_x{f}"] = P.metrics(pr.denoise_hu(y, f * s))["rmse_lung"]
            best = 1e9
            for gs in (0.5, 0.75, 1.0, 1.5, 2.0):
                k = int(2 * math.ceil(3 * gs) + 1); gg = torch.exp(-0.5 * ((torch.arange(k, device=dev) - k // 2) / gs) ** 2); gg = gg / gg.sum(); v = y[None, None]
                for ax in range(3):
                    sh = [1, 1, 1, 1, 1]; sh[2 + ax] = k; v = F.conv3d(F.pad(v, [k // 2 if (2 - i) == ax else 0 for i in range(3) for _ in (0, 1)], mode="replicate"), gg.view(sh))
                best = min(best, P.metrics(v[0, 0])["rmse_lung"])
            row["gauss_best"] = best; res.append(row); log(row)
        json.dump(res, open(os.path.join(a.out, "denoise.json"), "w"), indent=1)

    if a.stage == "recon":
        ring = {k: (float(v) if '.' in v else int(v)) for k, v in (e.split('=') for e in a.ring.split(','))} if a.ring else None
        P = Problem(truth, a.vox, ring=ring); results = {}; rp = os.path.join(a.out, f"recon{a.tag}.json")
        if os.path.exists(rp): results = json.load(open(rp))
        log("measurement", tuple(P.y.shape), "i0", P.i0, "sy2", P.sy2, "truth metrics (noise floor of resid)", P.metrics(truth))
        runs = [r for r in a.runs.split(";") if r]
        imgs, names = [truth], ["truth"]
        for spec in runs:
            kind, *kv = spec.split(","); kw = {k: float(v) for k, v in (e.split("=") for e in kv)}; name = spec.replace(",", "_").replace("=", "")
            t0 = time.time(); hist = None
            if kind == "pls": x = P.pls_recon(kw.get("beta", 1.0), int(kw.get("iters", 200)))
            elif kind == "fbp":                              # the study's RampFBP on this grid / ring
                from ct_laboratory.pipeline.generative import RampFBP
                fb = RampFBP(n_source=20, nx=truth.shape[0], dx=a.vox, scan=scan_for(a.vox), ring=ring); fb.prepare(truth.shape[0]); x = fb.sample(P.y); fb.release()
            elif kind == "fbpish": x = P.cg(torch.zeros_like(truth), 0.0, int(kw.get("iters", 10)))
            elif kind == "tf": x = sample_tf(pr, P, steps=int(kw.get("steps", 1000)), rho=kw.get("rho", 0.7), forward_step=int(kw.get("fs", 4)), seed=int(kw.get("seed", 0)))
            elif kind == "dds": x, hist = sample_dds(pr, P, steps=int(kw.get("steps", 50)), cg_iters=int(kw.get("cg", 5)), lam_hu=kw.get("lam", 0.0), eta=kw.get("eta", 0.85), t_max=kw.get("tmax", 999.0), seed=int(kw.get("seed", 0)), final_cg=int(kw.get("fcg", 0)), log=True)
            elif kind == "flower": x, hist = sample_flower(pr, P, steps=int(kw.get("steps", 50)), iters=int(kw.get("it", 20)), c=kw.get("c", 1.0), nu_min=kw.get("numin", 5.0), beta=kw.get("beta", 0.0), seed=int(kw.get("seed", 0)), log=True)
            elif kind == "ddsp": x, hist = sample_dds(pr, P, steps=int(kw.get("steps", 100)), cg_iters=int(kw.get("cg", 5)), eta=kw.get("eta", 0.85), seed=int(kw.get("seed", 0)), log=True, pcg=True)
            elif kind == "plsp": x = P.solve(torch.zeros_like(truth), 0.0, kw.get("beta", 10.0), int(kw.get("iters", 200)))
            elif kind == "red": x, hist = recon_red(pr, P, iters=int(kw.get("it", 30)), sd=kw.get("sd", 30.0), nu=kw.get("nu", 30.0), pcg=int(kw.get("pcg", 10)), log=True)
            elif kind == "reddiff": x, hist = recon_reddiff(pr, P, iters=int(kw.get("it", 1000)), lam=kw.get("lam", 1000.0), lr=kw.get("lr", 10.0), t_max=kw.get("tmax", 999.0), t_min=kw.get("tmin", 0.0), log=True)
            elif kind == "flowermean":                       # posterior mean of n Flower samples; calibration of the per-voxel std
                n = int(kw.get("n", 8)); xs = []
                for sd_ in range(n):
                    xi, _ = sample_flower(pr, P, steps=int(kw.get("steps", 50)), iters=int(kw.get("it", 20)), seed=sd_); xs.append(xi)
                xs = torch.stack(xs); x = xs.mean(0); sdv = xs.std(0); err = (x - truth).abs(); body = truth > -900
                hist = dict(single_rmse_lung=[P.metrics(v)["rmse_lung"] for v in xs], cover_1sd_body=((err <= sdv)[body].float().mean().item()),
                            cover_2sd_body=((err <= 2 * sdv)[body].float().mean().item()), mean_sd_body=sdv[body].mean().item(),
                            rms_err_body=err[body].pow(2).mean().sqrt().item(), corr_sd_err=torch.corrcoef(torch.stack([sdv[body], err[body]]))[0, 1].item())
                torch.save(sdv.half().cpu(), os.path.join(a.out, f"recon{a.tag}_{name}_sd.pt"))
            elif kind == "dps": x = sample_dps(pr, P, steps=int(kw.get("steps", 200)), zeta=kw.get("zeta", 1.0), seed=int(kw.get("seed", 0)))
            else: raise ValueError(kind)
            met = P.metrics(x); met["time_s"] = time.time() - t0; met["hist"] = hist; results[name] = met
            log(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in met.items() if k != "hist"})
            torch.save(x.half().cpu(), os.path.join(a.out, f"recon{a.tag}_{name}.pt")); imgs.append(x); names.append(f"{name}\n{met['rmse_lung']:.0f} HU")
            json.dump(results, open(rp, "w"), indent=1)
        png(os.path.join(a.out, f"recon{a.tag}_{int(time.time())}.png"), imgs, names, a.vox)


if __name__ == "__main__":
    main()
