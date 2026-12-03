"""Reconstructors: ConditionalRandomVariable p(x_hat | y); deterministic ones only implement `sample`."""
import os, time, torch
from .core import Deterministic
from .static_ring import StepShootRing, RING, SCAN
from .simulators import mu_to_hu


def _lap(x, wz):
    g = torch.zeros_like(x)
    for ax, w in ((0, 1.0), (1, 1.0), (2, wz)):
        t = w * torch.diff(x, dim=ax); hi = [slice(None)] * 3; lo = [slice(None)] * 3; hi[ax] = slice(1, None); lo[ax] = slice(0, -1)
        g[tuple(hi)] += t; g[tuple(lo)] -= t
    return g


def _lap_diag(shape, wz, device):
    d = torch.zeros(shape, device=device)
    for ax, w in ((0, 1.0), (1, 1.0), (2, wz)):
        hi = [slice(None)] * 3; lo = [slice(None)] * 3; hi[ax] = slice(1, None); lo[ax] = slice(0, -1); d[tuple(hi)] += w; d[tuple(lo)] += w
    return d


class PLSPCG(Deterministic):
    """Quadratic penalised least squares by preconditioned conjugate gradients, from x0 = 0, fixed iteration count.

        min_x 1/2 ||A x - y||^2 + beta/2 sum_pairs w (x_j - x_k)^2        6 neighbours, w = 1 in-plane, dx/dz across slices
    Solved on the field-of-view mask (A^T A 1 > mask_fraction x median).
    preconditioner: "zernike" (precomputed Zernike + Fourier model inside the inscribed circle, Jacobi in the corners),
                    "jacobi" or "identity".  The Zernike files are read from <inputs_dir>/<preconditioner_dir>; they are
                    computed once by `ctlab pipeline precompute` and shared by every node.
    Output: HU volume [nx, nx, n_z] on the reconstruction grid (dx, dx, slice of the scan plan).
    """

    def __init__(self, iters=24, beta=240.1, preconditioner="zernike", nx=512, dx=0.75, n_source=240, mu_water=0.02, mask_fraction=0.05,
                 preconditioner_dir="zernike_ring240_nx512", zernike_order=100, inputs_dir="/app/inputs", ring=None, scan=None):
        super().__init__()
        self.iters, self.beta, self.kind, self.nx, self.dx, self.n_source, self.mu_water, self.mask_fraction = iters, float(beta), preconditioner, nx, dx, n_source, mu_water, mask_fraction
        self.ring = {**RING, **(ring or {})}; self.scan = {**SCAN, **(scan or {})}; self.wz = dx / self.scan["dz"]
        self.pc_dir = os.path.join(inputs_dir, preconditioner_dir); self.N = zernike_order; self._M0 = None; self._op = None; self.grid_spacing_mm = [dx, dx, self.scan["dz"]]

    def _spec(self): return dict(nx=self.nx, dx=self.dx, n_source=self.n_source, ring=self.ring, scan=self.scan)

    def precompute(self, log=print):
        if self.kind == "zernike":
            from . import zernike; zernike.precompute(self.pc_dir, N=self.N, log=log, **self._spec())

    def _zernike(self):
        if self._M0 is None:
            from .zernike import ZernikePreconditioner; self._M0 = ZernikePreconditioner(self.pc_dir, self.beta, wz=self.wz, N=self.N, **self._spec())
        return self._M0

    def prepare(self, n_z, device="cuda"):
        """Operator, mask and preconditioner for a volume of n_z slices (shared by the doses of one case)."""
        op = StepShootRing(self.nx, self.nx, n_z, self.dx, self.dx, self.n_source, self.ring, self.scan, device=device)
        ata1 = op.back(op.fwd(torch.ones((self.nx, self.nx, n_z), device=device))); m = (ata1 > self.mask_fraction * ata1[ata1 > 0].median()).float()
        if self.kind == "identity": M = lambda r: r * m
        else:
            jac = torch.where(m > 0, 1.0 / (ata1 + self.beta * _lap_diag(ata1.shape, self.wz, device)).clamp_min(1e-12), torch.zeros_like(ata1))
            if self.kind == "jacobi": M = lambda r: r * jac
            elif self.kind == "zernike":
                M0 = self._zernike(); c = M0.circle_mask(); mc = m * c; jc = jac * (1 - c); M = lambda r: M0(r * mc) * mc + r * jc
            else: raise ValueError(self.kind)
        self._op = (n_z, op, m, M)

    def release(self):
        self._op = None; torch.cuda.empty_cache()

    def sample(self, given):
        """given: line integrals [n_rotation, n_pix] -> HU volume [nx, nx, n_z]"""
        y = given; n_z, op, m, M = self._op; beta, wz = self.beta, self.wz
        H = lambda x: op.back(op.fwd(x * m)) * m + beta * _lap(x * m, wz) * m
        b = op.back(y) * m; x = torch.zeros_like(b); r = b.clone(); z = M(r); p = z.clone(); rz = (r * z).sum()
        for _ in range(self.iters):
            Hp = H(p); alpha = rz / (p * Hp).sum(); x += alpha * p; r -= alpha * Hp
            z = M(r); rz_new = (r * z).sum(); p = z + (rz_new / rz) * p; rz = rz_new
        return mu_to_hu(x, self.mu_water)
