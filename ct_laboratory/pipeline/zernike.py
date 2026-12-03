"""Zernike + Fourier-complement preconditioner for unweighted quadratic PLS on the step-and-shoot static ring.

It depends only on the ring, the grid and the scan plan (not on the patient or the dose), so it is computed ONCE (`precompute`,
about 30 GPU-minutes, 5.6 GB) into a directory that every node then loads (`ZernikePreconditioner(directory, beta)`, about 1 minute).

Slab model: one slab = STEP slices (one table step).  Rotation i sees global slices Z0 + STEP i + w, w = 0..WIN-1.  A Fourier transform
over the slab index gives one Hermitian problem per z frequency theta on a slab vector u [pixels, STEP]:
    H_theta = E^H A0^T A0 E,   (E u)[w] = u[s(w)] exp(i theta n(w)).
Basis: real Zernike functions to order N on the inscribed circle, orthonormalised on the grid (Q), times the STEP slices of a slab.
The ring is (nearly) rotation symmetric, so H_Z = T^H Q^T H Q T is kept block diagonal in the angular index m.
    M = Q H_Z^-1 Q^H  +  Fourier filter 1 / (d + beta p) on the complement,
    H_Z(theta) = D(theta) + beta (L_xy (x) I + wz I (x) T_z(theta));  D and L_xy are stored, so beta and wz are load-time arguments.
Files: Q_N<N>.npy, pix.npy, kernel_d.npy, HZ_N<N>/{index.npz, pen_xy.npy, q000.npy ...}.
Global slice 0 must be the first slice of a slab (static_ring.rotation_plan).
"""
import math, time
from pathlib import Path
import numpy as np, torch
from .static_ring import StepShootRing, RING, SCAN


class Spec:
    def __init__(self, directory, nx=512, dx=0.75, n_source=240, nt=64, ring=RING, scan=SCAN, device="cuda"):
        self.OUT = Path(directory); self.NX = nx; self.DX = dx; self.NS = n_source; self.NT = nt; self.NQ = nt // 2 + 1
        self.WIN = scan["win_slices"]; self.STEP = scan["step_slices"]; self.Z0 = -(self.WIN // 2); self.ring = ring; self.scan = scan; self.DEV = device

    def window_projector(self, nz=216):
        return StepShootRing(self.NX, self.NX, nz, self.DX, self.DX, self.NS, self.ring, self.scan, device=self.DEV)


def circle(z):
    ii = torch.arange(z.NX, dtype=torch.float64) - (z.NX - 1) / 2; r2 = ii[:, None] ** 2 + ii[None, :] ** 2; pix = (r2 < (z.NX / 2) ** 2).view(-1).nonzero().flatten()
    return pix, ii[pix // z.NX].numpy(), ii[pix % z.NX].numpy()


def real_cols(N):
    rc = []
    for n in range(N + 1):
        for a in range(n % 2, n + 1, 2):
            rc.append(("c", n, a))
            if a > 0: rc.append(("s", n, a))
    return rc, [(n, m) for n in range(N + 1) for m in range(-n, n + 1, 2)]


def T_matrix(N, dev):
    rc, nm = real_cols(N); idx = {c: i for i, c in enumerate(rc)}; T = torch.zeros((len(rc), len(nm)), dtype=torch.complex64, device=dev); h = 1 / math.sqrt(2)
    for j, (n, m) in enumerate(nm):
        if m == 0: T[idx[("c", n, 0)], j] = 1
        else: T[idx[("c", n, abs(m))], j] = h; T[idx[("s", n, abs(m))], j] = 1j * h * (1 if m > 0 else -1)
    return T, np.array([n for n, _ in nm]), np.array([m for _, m in nm])


def lap_xy(x):
    o = 4 * x; o[..., 1:, :] -= x[..., :-1, :]; o[..., :-1, :] -= x[..., 1:, :]; o[..., :, 1:] -= x[..., :, :-1]; o[..., :, :-1] -= x[..., :, 1:]; return o


def _cexp(t): return complex(math.cos(t), math.sin(t))


def Tz(z, theta, wz, dev):
    """z part of the first-difference Laplacian on one slab at frequency theta: [STEP, STEP] complex"""
    S = z.STEP; M = torch.zeros((S, S), dtype=torch.complex64, device=dev)
    for s in range(S):
        M[s, s] += 2
        M[s, (s + 1) % S] -= (_cexp(theta) if s == S - 1 else 1); M[s, (s - 1) % S] -= (_cexp(-theta) if s == 0 else 1)
    return wz * M


class Slab:
    """data part of H_theta on [k, npix, STEP] complex blocks, with the window projector P (VoxelProjector3D, WIN slices)"""

    def __init__(self, z, P, pix, batch=8):
        self.z, self.P, self.pix, self.batch = z, P, pix.to(z.DEV), batch; g = z.Z0 + torch.arange(z.WIN)
        self.nw = torch.div(g, z.STEP, rounding_mode="floor").to(z.DEV); self.sw = (g % z.STEP).to(z.DEV); self.npix = int(pix.numel())

    def lift(self, u, th):
        z = self.z; ph = torch.polar(torch.ones(z.WIN, device=z.DEV), th * self.nw.float()); k = u.shape[0]
        w = torch.zeros((k, z.NX * z.NX, z.WIN), dtype=torch.complex64, device=z.DEV); w[:, self.pix, :] = u[:, :, self.sw] * ph
        w = w.view(k, z.NX, z.NX, z.WIN); return torch.cat([w.real, w.imag], 0).contiguous()

    def drop(self, wr, th):
        z = self.z; k = wr.shape[0] // 2; w = torch.complex(wr[:k], wr[k:]).reshape(k, z.NX * z.NX, z.WIN)[:, self.pix, :]; ph = torch.polar(torch.ones(z.WIN, device=z.DEV), -th * self.nw.float())
        return torch.zeros((k, self.npix, z.STEP), dtype=torch.complex64, device=z.DEV).index_add_(2, self.sw, w * ph)

    def H(self, u, th):
        z = self.z; out = torch.empty_like(u)
        for i in range(0, u.shape[0], self.batch):
            v = u[i:i + self.batch]; out[i:i + v.shape[0]] = self.drop(self.P.back_project(self.P.forward_project(self.lift(v, th))).reshape(2 * v.shape[0], z.NX, z.NX, z.WIN), th)
        return out


# ------------------------------------------------------------------ one-time precomputation
def precompute(directory, N=100, log=print, **spec):
    """Build every file the preconditioner needs.  Resumable: existing files are kept."""
    z = Spec(directory, **spec); z.OUT.mkdir(parents=True, exist_ok=True)
    if not (z.OUT / f"Q_N{N}.npy").exists(): _basis(z, N, log)
    if not (z.OUT / "kernel_d.npy").exists(): _kernel(z, log)
    _probe(z, N, log)
    log(f"preconditioner files complete in {z.OUT}")


def _basis(z, N, log):
    """real Zernike basis to order N on the inscribed circle, grid-orthonormalised by two rounds of Cholesky QR (float64)"""
    from scipy.special import eval_jacobi
    t0 = time.time(); pix, xi, xj = circle(z); R = z.NX / 2; key = np.round(2 * (xi ** 2 + xj ** 2)).astype(np.int64); uq, inv = np.unique(key, return_inverse=True)
    ru = np.sqrt(uq / 2) / R; xu = 1 - 2 * ru ** 2; ph = np.arctan2(xj, xi); rc, _ = real_cols(N)
    B = torch.empty((pix.numel(), len(rc)), dtype=torch.float64, device=z.DEV); rad = None; last = None
    for c, (kind, n, a) in enumerate(rc):
        if last != (n, a): rad = (ru ** a * eval_jacobi((n - a) // 2, a, 0, xu))[inv]; last = (n, a)
        B[:, c] = torch.from_numpy(rad * (np.cos(a * ph) if kind == "c" else np.sin(a * ph))).to(z.DEV)
    B /= B.norm(dim=0, keepdim=True)
    for _ in range(2):
        G = B.T @ B; L = torch.linalg.cholesky(G); Ri = torch.linalg.inv(L).T.contiguous(); del G
        for i in range(0, B.shape[0], 10000): B[i:i + 10000] = B[i:i + 10000] @ Ri
    np.save(z.OUT / f"Q_N{N}.npy", B.cpu().numpy().astype(np.float32)); np.save(z.OUT / "pix.npy", pix.numpy()); log(f"basis Q_N{N} {tuple(B.shape)} in {time.time() - t0:.0f} s")
    del B; torch.cuda.empty_cache()


def _kernel(z, log):
    """local impulse response of A^T A at the centre of the field, averaged over the STEP slice positions -> kernel_d.npy [NX, NX, 31], impulse at (0, 0, 15)"""
    dev = z.DEV; op = z.window_projector(216); k = torch.zeros((z.NX, z.NX, 31), device=dev)
    for sl in ((36, 110, 184), (37, 111, 185)):
        x = torch.zeros((z.NX, z.NX, 216), device=dev)
        for s in sl: x[z.NX // 2, z.NX // 2, s] = 1
        y = op.back(op.fwd(x))
        for s in sl: k += y[:, :, s - 15:s + 16] / 6
    k = torch.roll(k, (-(z.NX // 2), -(z.NX // 2)), (0, 1)); kf = torch.roll(torch.flip(k, (0, 1)), (1, 1), (0, 1)); k = 0.25 * (k + kf + torch.flip(k, (2,)) + torch.flip(kf, (2,)))
    np.save(z.OUT / "kernel_d.npy", k.cpu().numpy()); log(f"kernel: peak {float(k[0, 0, 15]):.4g}")
    del op; torch.cuda.empty_cache()


def _probe(z, N, log):
    """Probe build of the data part of H_Z (block diagonal in m) + exact xy-penalty blocks.
    One probe per (radial index k, slice s): sum over all m of eps_m q_(k,m) on slice s; block entries read back with conj(eps_m)."""
    dev = z.DEV; S = z.STEP; out = z.OUT / f"HZ_N{N}"; out.mkdir(exist_ok=True)
    if (out / "pen_xy.npy").exists() and all((out / f"q{q:03d}.npy").exists() for q in range(z.NQ)): return
    Q = torch.from_numpy(np.load(z.OUT / f"Q_N{N}.npy")).to(dev); T, nn, mm = T_matrix(N, dev); nc = T.shape[1]; kk = (nn - np.abs(mm)) // 2; KM = N // 2 + 1
    mt = torch.from_numpy(mm).to(dev); kt = torch.from_numpy(kk).to(dev); mi = mt + N
    pix = torch.from_numpy(np.load(z.OUT / "pix.npy")); op = z.window_projector(); SL = Slab(z, op.P, pix, batch=8)
    def synth(c):
        cr = torch.einsum("rc,bcs->brs", T, c); return torch.complex(torch.einsum("pr,brs->bps", Q, cr.real.contiguous()), torch.einsum("pr,brs->bps", Q, cr.imag.contiguous()))
    def anal(y):
        cr = torch.complex(torch.einsum("pr,bps->brs", Q, y.real.contiguous()), torch.einsum("pr,bps->brs", Q, y.imag.contiguous())); return torch.einsum("rc,brs->bcs", T.conj(), cr)
    Km = {m: (N - abs(m)) // 2 + 1 for m in range(-N, N + 1)}
    if not (out / "pen_xy.npy").exists():
        Lr = torch.empty((Q.shape[1], Q.shape[1]), device=dev); pd = pix.to(dev)
        for i in range(0, Q.shape[1], 64):
            img = torch.zeros((min(64, Q.shape[1] - i), z.NX * z.NX), device=dev); img[:, pd] = Q[:, i:i + 64].T; Lr[:, i:i + 64] = Q.T @ lap_xy(img.view(-1, z.NX, z.NX)).reshape(img.shape[0], -1)[:, pd].T
        Lc = T.mH @ Lr.to(torch.complex64) @ T; blocks = []
        for m in range(-N, N + 1): ix = (mt == m).nonzero().flatten(); ix = ix[torch.argsort(kt[ix])]; b = Lc[ix][:, ix]; blocks.append(0.5 * (b + b.mH).reshape(-1))
        np.save(out / "pen_xy.npy", torch.cat(blocks).cpu().numpy()); del Lr, Lc
    np.savez(out / "index.npz", N=N, S=S, NT=z.NT, WIN=z.WIN, Z0=z.Z0, m=np.arange(-N, N + 1), K=np.array([Km[m] for m in range(-N, N + 1)]))
    g = torch.Generator(device=dev).manual_seed(11); probes = [(k, s) for k in range(KM) for s in range(S)]
    for q in range(z.NQ):
        # the random phases are drawn for every q (also the ones already on disk) so a resumed build equals an uninterrupted one
        th = 2 * math.pi * q / z.NT; t0 = time.time(); skip = (out / f"q{q:03d}.npy").exists(); Hm = None if skip else torch.zeros((2 * N + 1, KM, S, KM, S), dtype=torch.complex64, device=dev)
        for i in range(0, len(probes), 8):
            pb = probes[i:i + 8]; eps = torch.exp(2j * math.pi * torch.rand((len(pb), 2 * N + 1), device=dev, generator=g)).to(torch.complex64)
            if skip: continue
            c = torch.zeros((len(pb), nc, S), dtype=torch.complex64, device=dev)
            for b, (k, s) in enumerate(pb): sel = kt == k; c[b, sel, s] = eps[b, mi[sel]]
            a = anal(SL.H(synth(c), th))
            for b, (k, s) in enumerate(pb): ok = (mt.abs() + 2 * k) <= N; Hm[mi[ok], kt[ok], :, k, s] = a[b, ok, :] * eps[b, mi[ok]].conj()[:, None]
        if skip: continue
        blocks = []
        for m in range(-N, N + 1): K = Km[m]; b = Hm[m + N, :K, :, :K, :].reshape(K * S, K * S); blocks.append((0.5 * (b + b.mH)).reshape(-1))
        np.save(out / f"q{q:03d}.npy", torch.cat(blocks).cpu().numpy()); log(f"z frequency {q + 1}/{z.NQ} in {time.time() - t0:.0f} s")
    del Q, op, SL; torch.cuda.empty_cache()


# ------------------------------------------------------------------ load + apply
class ZernikePreconditioner:
    """z = M(r) for r float32 [NX, NX, nz] on the GPU, any nz.  Defined on the inscribed circle (see circle_mask)."""

    def __init__(self, directory, beta, wz=0.5, N=100, floor=0.1, log=print, **spec):
        z = self.z = Spec(directory, **spec); dev = self.dev = z.DEV; t0 = time.time(); self.beta = beta; self.wz = wz; self.floor = floor; self._C = {}
        d = z.OUT / f"HZ_N{N}"
        need = [z.OUT / f"Q_N{N}.npy", z.OUT / "pix.npy", z.OUT / "kernel_d.npy", d / "index.npz", d / "pen_xy.npy"] + [d / f"q{q:03d}.npy" for q in range(z.NQ)]
        miss = [str(p) for p in need if not p.exists()]
        if miss: raise FileNotFoundError(f"preconditioner files missing in {z.OUT} (run `ctlab pipeline precompute`): {miss[:3]}{' ...' if len(miss) > 3 else ''}")
        tau = torch.full((z.NQ,), 1e30, device=dev)                      # complement handled by the Fourier filter, not a scalar
        self.kd = torch.from_numpy(np.load(z.OUT / "kernel_d.npy")).to(dev)
        ix = np.load(d / "index.npz"); S = self.S = int(ix["S"]); Ks = ix["K"]; ms = ix["m"]; assert int(ix["NT"]) == z.NT and S == z.STEP
        self.Q = torch.from_numpy(np.load(z.OUT / f"Q_N{N}.npy")).to(dev); self.T, nn, mm = T_matrix(N, dev); self.pix = torch.from_numpy(np.load(z.OUT / "pix.npy")).to(dev)
        mt = torch.from_numpy(mm).to(dev); kt = torch.from_numpy((nn - np.abs(mm)) // 2).to(dev); self.tau = tau
        pen = torch.from_numpy(np.load(d / "pen_xy.npy")).to(dev); D = torch.stack([torch.from_numpy(np.load(d / f"q{q:03d}.npy")) for q in range(z.NQ)]).to(dev)
        self.blocks = []; o = 0; op_ = 0; eyeS = torch.eye(S, device=dev, dtype=torch.complex64); Tzs = torch.stack([Tz(z, 2 * math.pi * q / z.NT, wz, dev) for q in range(z.NQ)])
        for m, K in zip(ms.tolist(), Ks.tolist()):
            n = K * S; Dm = D[:, o:o + n * n].reshape(z.NQ, n, n); o += n * n; Lm = pen[op_:op_ + K * K].reshape(K, K); op_ += K * K; eyeK = torch.eye(K, device=dev, dtype=torch.complex64)
            Hm = Dm + beta * (torch.kron(Lm, eyeS)[None] + torch.stack([torch.kron(eyeK, Tzs[q]) for q in range(z.NQ)])); Hm = 0.5 * (Hm + Hm.mH); ev, V = torch.linalg.eigh(Hm.to(torch.complex128))
            ev = ev.clamp_min(1e-6 * ev.amax(1, keepdim=True)); W = ((V / ev[:, None, :]) @ V.mH).to(torch.complex64) - (1 / self.tau)[:, None, None] * torch.eye(n, device=dev, dtype=torch.complex64)
            sel = (mt == m).nonzero().flatten(); sel = sel[torch.argsort(kt[sel])]; self.blocks.append((sel, W))
        del D, pen
        log(f"Zernike preconditioner N {N} beta {beta:.4g}: {len(self.blocks)} blocks, loaded in {time.time() - t0:.0f} s, GPU {torch.cuda.memory_allocated() / 2**30:.1f} GB")

    def circle_mask(self):
        z = self.z; c = torch.zeros(z.NX * z.NX, device=self.dev); c[self.pix] = 1; return c.view(z.NX, z.NX, 1)

    def _filter(self, nzp):
        """1 / (d + beta p) on the rfftn grid of a [NX, NX, nzp] box: d = spectrum of the local impulse response of A^T A, p = Laplacian symbol"""
        z = self.z
        if nzp not in self._C:
            k = torch.zeros((z.NX, z.NX, nzp), device=self.dev); k[:, :, :16] = self.kd[:, :, 15:]; k[:, :, -15:] = self.kd[:, :, :15]; d = torch.fft.rfftn(k).real; d = d.clamp_min(self.floor * float(d.max()))
            fx = 2 - 2 * torch.cos(2 * math.pi * torch.fft.fftfreq(z.NX, device=self.dev)); fz = 2 - 2 * torch.cos(2 * math.pi * torch.fft.rfftfreq(nzp, device=self.dev))
            self._C = {nzp: 1.0 / (d + self.beta * (fx[:, None, None] + fx[None, :, None] + self.wz * fz[None, None, :]))}
        return self._C[nzp]

    def _pq(self, v):
        f = v.reshape(-1, v.shape[2]); f[self.pix] -= self.Q @ (self.Q.T @ f[self.pix]); return v

    def __call__(self, r):
        z = self.z; nz = r.shape[2]; zz = self._zern(r); nzp = max(z.NT, 2 * math.ceil(nz / self.S / 2)) * self.S
        x = torch.zeros((z.NX, z.NX, nzp), device=self.dev); x[:, :, :nz] = self._pq(r.clone())
        return zz + self._pq(torch.fft.irfftn(torch.fft.rfftn(x) * self._filter(nzp), s=x.shape)[:, :, :nz].contiguous())

    def _zern(self, r):
        z = self.z; S = self.S; nz = r.shape[2]; nt = max(z.NT, 2 * math.ceil(nz / S / 2)); x = torch.zeros((z.NX * z.NX, nt * S), device=self.dev); x[:, :nz] = r.reshape(-1, nz)
        R = torch.fft.rfft(x.view(-1, nt, S), dim=1); del x
        nq = R.shape[1]; qi = torch.round(torch.arange(nq, device=self.dev) * z.NT / nt).long().clamp_max(z.NQ - 1); Rp = R[self.pix].reshape(self.pix.numel(), -1)
        c = self.T.mH @ torch.complex(self.Q.T @ Rp.real, self.Q.T @ Rp.imag); c = c.view(-1, nq, S); o = torch.zeros_like(c)
        for sel, W in self.blocks:
            K = sel.numel(); v = c[sel].permute(1, 0, 2).reshape(nq, K * S); o[sel] = torch.einsum("qij,qj->qi", W[qi], v).view(nq, K, S).permute(1, 0, 2)
        cr = self.T @ o.reshape(o.shape[0], -1); R = R / self.tau[qi][None, :, None]; R[self.pix] += torch.complex(self.Q @ cr.real, self.Q @ cr.imag).view(-1, nq, S)
        return torch.fft.irfft(R, n=nt, dim=1).reshape(z.NX, z.NX, nt * S)[:, :, :nz].contiguous()
