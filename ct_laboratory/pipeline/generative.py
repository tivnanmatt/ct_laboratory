"""Analytic and generative reconstructors for sparse-source static CT (recon-algorithm study).

    RampFBP        ramp filter along each source's detector arc + system adjoint, normalised by a water-cylinder response (not exact FDK)
    EigenFBP       single-pass eigen FBP: one back projection filtered by the precomputed Zernike + Fourier model of the
                   model_n_source ring Hessian, scaled by model_n_source / n_source (the angular-average filter)
    LatentFlower   Flower with the MAISI v2 latent prior: per step destination estimate z1 = z + tau v(z, t), decode, proximal
                   data-fidelity CG in image space (weight lam0 / nu_t^2), encode, re-noise to the next time
    LatentDPS      DPS with the MAISI v2 latent prior: z <- z + v dt - zeta grad_z ||y - A D(z + tau v)||, gradient through the
                   tiled decoder and the velocity network; zeta fixed at the first step so the guidance step = rho x the flow step

All share PLSPCG's operator and field-of-view mask (`prepare`).  The generative ones need the noise level: the runner calls
`set_measurement(i0=...)` (photons per pixel per source per rotation) before `sample`.
"""
import math, time, torch, torch.nn.functional as F
from .reconstructors import PLSPCG
from .simulators import hu_to_mu, mu_to_hu


class RampFBP(PLSPCG):
    def __init__(self, n_source=20, **kw):
        kw.setdefault("preconditioner", "identity"); super().__init__(n_source=n_source, **kw)

    def precompute(self, log=print): pass

    def prepare(self, n_z, device="cuda"):
        super().prepare(n_z, device); n_z, op, m, _ = self._op
        xx = (torch.arange(self.nx, device=device) - (self.nx - 1) / 2) * self.dx; cyl = ((xx[:, None] ** 2 + xx[None, :] ** 2) < 170.0 ** 2).float()[:, :, None].expand(-1, -1, n_z) * self.mu_water
        resp = self._raw(op.fwd(cyl.contiguous())) / self.mu_water; k = 31; g = torch.exp(-0.5 * ((torch.arange(k, device=device) - k // 2) / 8.0) ** 2); g = g / g.sum()
        sm = lambda v: F.conv2d(F.conv2d(v.permute(2, 0, 1)[:, None], g[None, None, :, None], padding=(k // 2, 0)), g[None, None, None, :], padding=(0, k // 2))[:, 0].permute(1, 2, 0)
        w = (cyl > 0).float(); nrm = sm(resp * w) / sm(w).clamp_min(1e-3); nrm = torch.where(sm(w) > 0.05, nrm, nrm[w > 0].median())
        self._nrm = nrm.clamp_min(0.2 * nrm[w > 0].median())

    def _raw(self, y):
        n_z, op, m, _ = self._op; NS, NM, nu, nv = self.n_source, self.ring["modules_per_source"], self.ring["n_u"], self.ring["n_v"]
        nr = y.shape[0]; q = y.reshape(nr, NS, NM, nv, nu); mods = op.pairs[:, 1].reshape(NS, NM).cpu(); L = NM * nu; n = 1 << math.ceil(math.log2(2 * L))
        f = torch.fft.rfftfreq(n, d=1.0).to(y.device); ramp = f.abs() * (0.5 * (1 + torch.cos(math.pi * f / 0.5))); out = torch.zeros_like(q)   # Hann-apodised ramp
        for k in range(NS):
            mk = mods[k]; gap = (mk[1:] - mk[:-1]) > 1; order = torch.arange(NM) if not gap.any() else torch.roll(torch.arange(NM), -int(gap.nonzero()[0, 0]) - 1)
            u = q[:, k][:, order].reshape(nr, L, nv); pad = F.pad(u.permute(0, 2, 1), (0, n - L))
            fl = torch.fft.irfft(torch.fft.rfft(pad, dim=-1) * ramp, n=n, dim=-1)[..., :L].permute(0, 2, 1).reshape(nr, NM, nv, nu); out[:, k] = fl[:, torch.argsort(order)]
        return op.back(out.reshape(nr, -1)) * m

    def release(self):
        self._nrm = None; super().release()

    def sample(self, given):
        return mu_to_hu(self._raw(given) / self._nrm, self.mu_water)


class EigenFBP(PLSPCG):
    def __init__(self, n_source=20, model_n_source=240, beta=240.1, **kw):
        kw.setdefault("preconditioner", "zernike"); super().__init__(n_source=n_source, beta=beta, **kw); self.model_n_source = model_n_source

    def _spec(self): return dict(nx=self.nx, dx=self.dx, n_source=self.model_n_source, ring=self.ring, scan=self.scan)

    def prepare(self, n_z, device="cuda"):
        from .static_ring import StepShootRing
        op = StepShootRing(self.nx, self.nx, n_z, self.dx, self.dx, self.n_source, self.ring, self.scan, device=device)
        ata1 = op.back(op.fwd(torch.ones((self.nx, self.nx, n_z), device=device))); m = (ata1 > self.mask_fraction * ata1[ata1 > 0].median()).float()
        self._op = (n_z, op, m, None); self._ata1 = ata1 * m

    def release(self):
        self._ata1 = None; super().release()

    def sample(self, given):
        n_z, op, m, _ = self._op; M0 = self._zernike(); c = M0.circle_mask(); b = op.back(given) * m
        x = (self.model_n_source / self.n_source) * M0(b * c) * c * m + (b / self._ata1.clamp_min(1e-6)) * (1 - c) * m
        return mu_to_hu(x, self.mu_water)


class _Latent(PLSPCG):
    """Shared set-up of the latent generative reconstructors (operator, mask, MAISI prior, noise level)."""

    def __init__(self, n_source=20, steps=30, seed=0, weights_dir="maisi", inputs_dir="/app/inputs", **kw):
        kw.setdefault("preconditioner", "identity"); super().__init__(n_source=n_source, inputs_dir=inputs_dir, **kw)
        import os; self.steps, self.seed, self.weights = int(steps), int(seed), os.path.join(inputs_dir, weights_dir); self._prior = None; self._i0 = None; self.history = None

    def precompute(self, log=print):
        from .maisi import download; download(self.weights, log=log)

    def set_measurement(self, i0=None, **_): self._i0 = i0

    def prepare(self, n_z, device="cuda"):
        super().prepare(n_z, device); n_z, op, m, _ = self._op; self._ata1 = op.back(op.fwd(torch.ones((self.nx, self.nx, n_z), device=device))) * m
        from .maisi import MAISIPrior; self._prior = MAISIPrior(self.weights, n_z, device=device)

    def release(self):
        if self._prior is not None: self._prior.release()
        self._prior = None; self._ata1 = None; super().release()

    def A(self, mu): n_z, op, m, _ = self._op; return op.fwd(mu * m)
    def AT(self, r): n_z, op, m, _ = self._op; return op.back(r) * m
    def resid(self, hu, y): return ((self.A(hu_to_mu(hu, self.mu_water)) - y).norm() / y.norm()).item()


class LatentFlower(_Latent):
    def __init__(self, cg_iters=5, s_hu=100.0, **kw):
        super().__init__(**kw); self.K, self.s_hu = int(cg_iters), float(s_hu)

    def prox(self, mu_hat, lam, y):
        """argmin 1/2 ||A mu - y||^2 + lam/2 ||mu - mu_hat||^2 on the mask; Jacobi-preconditioned CG warm-started at mu_hat."""
        n_z, op, m, _ = self._op; b = self.AT(y)
        H = lambda v: self.AT(self.A(v)) + lam * v * m; Pc = lambda r: r * m / (self._ata1 + lam)
        x = mu_hat * m; r = (b + lam * mu_hat * m) - H(x); z = Pc(r); p = z.clone(); rz = (r * z).sum()
        for _ in range(self.K):
            Hp = H(p); al = rz / (p * Hp).sum().clamp_min(1e-30); x = x + al * p; r = r - al * Hp; z = Pc(r); rzn = (r * z).sum(); p = z + (rzn / rz) * p; rz = rzn
        return x * m + mu_hat * (1 - m)

    @torch.no_grad()
    def sample(self, given):
        y = given; pr = self._prior; nz = self._op[0]; assert self._i0, "LatentFlower needs set_measurement(i0=...)"
        sy2 = (torch.exp(y).mean() / self._i0).item(); lam0 = sy2 / (self.mu_water * self.s_hu / 1000) ** 2
        g = torch.Generator(device=y.device).manual_seed(self.seed); ts = pr.timesteps(self.steps); z = torch.randn(pr.zshape, device=y.device, generator=g); hist = []; t0 = time.time()
        for i in range(self.steps):
            tau, tau2 = float(ts[i]) / 1000, float(ts[i + 1]) / 1000
            z1 = z + tau * pr.velocity(z, ts[i]); img = pr.decode(z1); xh = pr.from_prior(img, nz)
            nu2 = tau ** 2 / (tau ** 2 + (1 - tau) ** 2); lam = lam0 / max(nu2, 1e-4); x = mu_to_hu(self.prox(hu_to_mu(xh, self.mu_water), lam, y), self.mu_water)
            hist.append(dict(step=i, tau=tau, lam=lam, resid_prior=self.resid(xh, y), resid_refined=self.resid(x, y), seconds=round(time.time() - t0, 1)))
            print(time.strftime("%H:%M:%S"), "flower", hist[-1], flush=True)
            if i < self.steps - 1: z = (1 - tau2) * pr.encode(pr.to_prior(x, fill=img)) + tau2 * torch.randn(z.shape, device=y.device, generator=g)
        self.history = dict(hist=hist, lam0=lam0); return x


class LatentDPS(_Latent):
    def __init__(self, rho=1.0, **kw):
        super().__init__(**kw); self.rho = float(rho)

    def sample(self, given):
        y = given; pr = self._prior; nz = self._op[0]; MUW = self.mu_water
        g = torch.Generator(device=y.device).manual_seed(self.seed); ts = pr.timesteps(self.steps); z = torch.randn(pr.zshape, device=y.device, generator=g); hist = []; zeta = None; t0 = time.time()
        with torch.enable_grad():
            for i in range(self.steps):
                tau, tau2 = float(ts[i]) / 1000, float(ts[i + 1]) / 1000; dt = tau - tau2
                zz = z.detach().clone().requires_grad_(True); v = pr.velocity(zz, ts[i]); z1 = zz + tau * v
                with torch.no_grad():
                    img = pr.decode(z1.detach()); xh = pr.from_prior(img, nz); r = self.A(hu_to_mu(xh, MUW)) - y; rn = r.norm()
                    gimg = torch.zeros_like(img); inside = (img[:, :, :nz] > 0) & (img[:, :, :nz] < 1)
                    gimg[:, :, :nz] = (self.AT(r) / rn * (MUW * 2.0)).flip(1) * inside                     # d ||r|| / d prior image (clamp-aware)
                gz1 = pr.decode_vjp(z1.detach(), gimg); (z1 * gz1).sum().backward(); gr = zz.grad.detach(); del zz, z1
                if zeta is None: zeta = self.rho * (v.detach() * dt).norm().item() / gr.norm().item()
                z = (z + v.detach() * dt - zeta * gr).detach()
                hist.append(dict(step=i, tau=tau, resid=(rn / y.norm()).item(), vstep=(v.detach() * dt).norm().item(), gstep=zeta * gr.norm().item(), seconds=round(time.time() - t0, 1)))
                print(time.strftime("%H:%M:%S"), "dps", hist[-1], flush=True); del v, gr, gz1; torch.cuda.empty_cache()
        with torch.no_grad(): x = pr.from_prior(pr.decode(z), nz)
        self.history = dict(hist=hist, zeta=zeta); return x
