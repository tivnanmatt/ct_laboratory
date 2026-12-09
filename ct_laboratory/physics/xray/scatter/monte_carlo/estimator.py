"""Scatter field from a LOW-COUNT photon log: counts -> smooth expectation.

The raw histogram K[view, iu, iv] of detected scattered photons (per emitted photon) is Poisson and very sparse at the counts we can afford.
Object scatter, however, is a low-frequency function of position on the detector arc and of the source angle, so the estimator imposes
exactly that prior: for every source the lit panels are laid side by side along the arc (in order of angle relative to the source), giving an
array [source, arc pixel, row], and the counts are smoothed with a separable Gaussian along source (circular), arc and row.  A normalised
kernel average of Poisson counts is the maximum-likelihood estimate of a locally constant rate, and it is LINEAR in the counts, so the
gradient passes through it unchanged.  The bandwidths are chosen by held-out Poisson likelihood (`select`): the log is split in two halves,
one is smoothed, the other scores it.

The spectrum of the scatter is estimated separately as a function of arc slot only (pooled over sources and pixels): scatter[ray, E] =
field[ray] * shape[slot(ray), E].
"""
import math, numpy as np, torch
import torch.nn.functional as F


def _gauss(sigma, device):
    r = max(1, int(math.ceil(3 * sigma))); x = torch.arange(-r, r + 1, device=device, dtype=torch.float32); k = torch.exp(-0.5 * (x / sigma) ** 2); return k / k.sum(), r


def _smooth(x, dim, sigma, circular):
    """Gaussian along `dim`; circular or edge-normalised (zero padding divided by the kernel mass inside)"""
    if sigma <= 0 or x.shape[dim] == 1: return x
    k, r = _gauss(sigma, x.device); n = x.shape[dim]; x = x.movedim(dim, -1); sh = x.shape; x = x.reshape(-1, 1, n)
    if circular:
        reps = int(math.ceil(r / n)); xp = torch.cat([x] * (2 * reps + 1), dim=-1)[..., reps * n - r: (reps + 1) * n + r]; y = F.conv1d(xp, k[None, None])
    else:
        y = F.conv1d(x, k[None, None], padding=r) / F.conv1d(torch.ones(1, 1, n, device=x.device), k[None, None], padding=r)
    return y.reshape(sh).movedim(-1, dim)


class ScatterFieldEstimator(torch.nn.Module):
    def __init__(self, views, pairs, n_u, n_v, sigma_source=None, sigma_u=24.0, sigma_v=8.0, sigma_e=1.0, sigma_slot=1.0):
        """views / pairs: the projector's view table.  sigma_source in sources (default: 6 degrees of source angle), sigma_u / sigma_v in pixels."""
        super().__init__(); v = views.detach().cpu().double().numpy(); p = pairs.cpu().numpy(); S, C, U = v[:, 0:3], v[:, 3:6], v[:, 6:9]
        ns = int(p[:, 0].max()) + 1; nl = np.bincount(p[:, 0], minlength=ns); assert (nl == nl[0]).all(), "every source must light the same number of panels"
        self.n_source, self.n_slot, self.n_u, self.n_v = ns, int(nl[0]), n_u, n_v
        axis = C[:, :2].mean(0); a_s = np.arctan2(S[:, 1] - axis[1], S[:, 0] - axis[0]); a_c = np.arctan2(C[:, 1] - axis[1], C[:, 0] - axis[0])
        rel = np.angle(np.exp(1j * (a_c - a_s - np.pi)))                                   # panel angle relative to the point opposite the source
        order = np.lexsort((rel, p[:, 0])); slot = np.empty(len(p), np.int64); slot[order] = np.tile(np.arange(self.n_slot), ns)
        tang = np.stack([-np.sin(a_c), np.cos(a_c), np.zeros_like(a_c)], 1); flip = (U * tang).sum(1) < 0                 # u must increase with the relative angle
        a_src = np.zeros(ns); a_src[p[:, 0]] = a_s; src_rank = np.argsort(np.argsort(a_src))                                 # sources in angular order
        self.register_buffer("slot", torch.as_tensor(slot)); self.register_buffer("flip", torch.as_tensor(flip)); self.register_buffer("src", torch.as_tensor(src_rank[p[:, 0]]))
        self.sigma_source = sigma_source if sigma_source is not None else 6.0 / 360.0 * ns; self.sigma_u, self.sigma_v, self.sigma_e, self.sigma_slot = sigma_u, sigma_v, sigma_e, sigma_slot

    def to_arc(self, K):
        """[n_view, n_u, n_v] -> [source, slot * n_u, n_v]"""
        K = torch.where(self.flip[:, None, None], K.flip(1), K); A = K.new_zeros(self.n_source, self.n_slot, self.n_u, self.n_v); A[self.src, self.slot] = K
        return A.reshape(self.n_source, self.n_slot * self.n_u, self.n_v)

    def from_arc(self, A):
        K = A.reshape(self.n_source, self.n_slot, self.n_u, self.n_v)[self.src, self.slot]; return torch.where(self.flip[:, None, None], K.flip(1), K)

    def field(self, K, sigmas=None):
        """raw counts per emitted photon [n_view, n_u, n_v] -> smooth expectation, same shape"""
        ss, su, sv = sigmas or (self.sigma_source, self.sigma_u, self.sigma_v); A = self.to_arc(K)
        A = _smooth(A, 0, ss, True); A = _smooth(A, 1, su, False); A = _smooth(A, 2, sv, False); return self.from_arc(A)

    def shape(self, H):
        """energy histogram [slot, n_E] -> normalised spectral shape [slot, n_E] (sums to 1 over E)"""
        H = _smooth(_smooth(H, 0, self.sigma_slot, False), 1, self.sigma_e, False); return H / H.sum(1, keepdim=True).clamp_min(1e-30)

    def forward(self, K, H):
        """-> scatter probability per emitted photon [n_view, n_u, n_v, n_E]"""
        return self.field(K)[..., None] * self.shape(H)[self.slot][:, None, None, :]

    @torch.no_grad()
    def select(self, KA, KB, grid_source=None, grid_u=(6, 12, 24, 48, 96), grid_v=(2, 4, 8, 16, 1e3), set_best=True):
        """bandwidths by held-out Poisson likelihood: KA, KB = histograms of two independent halves of the log (same histories each).
        Returns [(sigma_source, sigma_u, sigma_v, mean held-out deviance per pixel)] sorted best first."""
        gs = grid_source or [self.sigma_source * f for f in (0.25, 0.5, 1.0, 2.0, 4.0)]; res = []
        for ss in gs:
            for su in grid_u:
                for sv in grid_v:
                    lam = self.field(KA, (ss, su, sv)).clamp_min(1e-30); dev = 2 * (torch.xlogy(KB, KB / lam) - KB + lam).mean()
                    lam2 = self.field(KB, (ss, su, sv)).clamp_min(1e-30); dev = 0.5 * (dev + 2 * (torch.xlogy(KA, KA / lam2) - KA + lam2).mean())
                    res.append((float(ss), float(su), float(sv), float(dev)))
        res.sort(key=lambda r: r[3])
        if set_best: self.sigma_source, self.sigma_u, self.sigma_v = res[0][:3]
        return res
