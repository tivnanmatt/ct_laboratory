"""Differentiable Monte Carlo scatter operator for `XraySystem`.

Forward.  MC-GPU transports `histories` photons through the voxel tissue model (material class + density) and logs every scattered photon
that reaches a lit detector pixel.  The log is histogrammed (pixel, and energy by arc slot), turned into a smooth scatter field by
`ScatterFieldEstimator`, and scaled to the photons the x-ray system emits:

    scatter[ray, exposure, E] = N_emitted[source(ray), exposure] * field[ray] * shape[slot(ray), E]
    N_emitted = (photons per ray in air) * (accepted solid angle of the source) / (solid angle of the pixel)

Backward (Geva, Schechner, Chernyak, Gupta, "X-ray Computed Tomography Through Scatter", ECCV 2018; score-function path derivative as in
Gkioulekas, Levin, Zickler, "An evaluation of computational imaging techniques for heterogeneous inverse scattering", ECCV 2016).
The expected count in a detector bin is an integral over photon paths, i = N * integral 1{path -> bin} P(path), so

    d i / d theta = N * integral 1{path -> bin} P(path) * d log P(path) / d theta        (Geva Eqs. 19-21)

and the SAME paths that were simulated forward estimate the derivative: each logged photon contributes its score d log P / d theta.  With the
material class of a voxel fixed and its density rho_v the parameter, every cross section in the voxel scales with rho_v, and Geva's Eqs. 22-26
reduce to

    d log P(path) / d rho_v = (number of scatter events of the path in voxel v) / rho_v  -  sum over segments b of (mu / rho)_class(v)(E_b) * l_v,b

where l_v,b is the length of segment b (source -> first scatter -> ... -> detector) inside voxel v and E_b the photon energy on it.
The first term deposits a point at each scatter vertex, the second back-projects each path segment with the mass attenuation coefficient: the
adjoint is "integration along the forward-simulated paths".  The log is kept from the forward call (no second simulation); the estimator is
stochastic but unbiased for the expected scatter at the logged statistics (photons with more than HREC_MAXV scatter events are left out of the
gradient; their share is reported in `last["truncated"]`).
"""
import math, numpy as np, torch
from .mcgpu import MCGPU, ring_panels
from .estimator import ScatterFieldEstimator
from .tissue import TissueModel, TISSUES
from .mcgpu_patch import HREC_MAXV


def path_score_backproject(rec, w, k, rho, M, b, S, mu_rho_fn, step_mm=None, chunk=200000):
    """sum_r w_r * d log P_r / d rho  ->  [X, Y, Z].   rec: photon log (world mm, keV); w [n_rec] weights; k, rho: tissue model;
    mu_rho_fn(class index tensor, energy keV tensor) -> mass attenuation [1/mm per g/cm^3]"""
    dev = rho.device; d = torch.diagonal(M).to(dev).float(); lo = b.to(dev).float() - d / 2; shape = torch.tensor(rho.shape, device=dev); hi = lo + d * shape
    step = float(d.min()) / 2 if step_mm is None else step_mm; g = torch.zeros(rho.numel(), device=dev, dtype=torch.float64); kf = k.reshape(-1).long(); nyz = (shape[1] * shape[2]).item(); nz = shape[2].item()
    ok = (rec["nsc"] <= HREC_MAXV) & (w != 0); idx = torch.nonzero(ok)[:, 0]

    def vox(p):
        ijk = ((p - lo) / d).floor().long(); inside = ((ijk >= 0) & (ijk < shape)).all(-1); ijk = ijk.clamp_min(0).minimum(shape - 1)
        return ijk[..., 0] * nyz + ijk[..., 1] * nz + ijk[..., 2], inside

    for c in range(0, len(idx), chunk):
        ii = idx[c:c + chunk]; nsc = rec["nsc"][ii]; ww = w[ii].double(); P = torch.cat([S[rec["src"][ii]][:, None], rec["vert"][ii], rec["hit"][ii][:, None]], 1)          # [n, MAXV + 2, 3]
        E = torch.cat([rec["e0"][ii][:, None], rec["ev"][ii]], 1)                                                                                                   # energy on segment b
        # scatter vertices: + w / rho
        for v in range(HREC_MAXV):
            m = nsc > v
            if not m.any(): break
            f, inside = vox(P[m, v + 1]); g.index_add_(0, f[inside], (ww[m] / rho.reshape(-1)[f].double())[inside])
        # segments: - w * (mu / rho)(E_b) * length in voxel
        for s in range(HREC_MAXV + 1):
            m = nsc >= s
            if not m.any(): break
            a = P[m, s]; e = torch.where((nsc[m] == s)[:, None], rec["hit"][ii][m], P[m, min(s + 1, HREC_MAXV)]); dirv = e - a; L = dirv.norm(dim=1).clamp_min(1e-6)
            inv = 1.0 / torch.where(dirv.abs() < 1e-9, torch.full_like(dirv, 1e-9), dirv); t0 = (lo - a) * inv; t1 = (hi - a) * inv                                 # clip to the voxel box
            ta = torch.minimum(t0, t1).amax(1).clamp(0, 1); tb = torch.maximum(t0, t1).amin(1).clamp(0, 1); keep = tb > ta
            if not keep.any(): continue
            a, dirv, L, ta, tb, es, wk = a[keep], dirv[keep], L[keep], ta[keep], tb[keep], E[m, s][keep], ww[m][keep]; seg = (tb - ta) * L
            for c2 in range(0, len(a), 20000):
                sl = slice(c2, c2 + 20000); n = max(1, int(math.ceil(float(seg[sl].max()) / step))); u = (torch.arange(n, device=dev) + 0.5) / n
                pts = a[sl, None] + (ta[sl, None] + u[None] * (tb[sl] - ta[sl])[:, None])[..., None] * dirv[sl, None]; f, inside = vox(pts)
                val = -(wk[sl] * (seg[sl] / n).double())[:, None] * mu_rho_fn(kf[f], es[sl][:, None].expand(-1, n)).double()
                g.index_add_(0, f[inside], val[inside])
    return g.reshape(rho.shape).float()


class _MonteCarloCounts(torch.autograd.Function):
    """rho -> (K [n_view, n_u, n_v], H [slot, n_E]): scattered photons per emitted photon of one source; backward = path-score back projection"""

    @staticmethod
    def forward(ctx, rho, model):
        K, H = model._simulate(rho); ctx.model = model; ctx.save_for_backward(rho); return K, H

    @staticmethod
    def backward(ctx, gK, gH):
        model = ctx.model; rho, = ctx.saved_tensors; rec = model.last["rec"]; m = rec["view"] >= 0; w = torch.zeros(len(m), device=rho.device)
        if gK is not None: w[m] += gK[rec["view"][m], rec["iu"][m], rec["iv"][m]]
        if gH is not None: w[m] += gH[model.estimator.slot[rec["view"][m]], model._ebin(rec["e"][m])]
        w = w * model.last["weight"] / model.last["histories_per_source"]
        return path_score_backproject(rec, w, model.k, rho, model.M, model.b, model.last["S"], model.tissue_mu_rho, model.step_mm), None


class MonteCarloScatterModel(torch.nn.Module):
    """Object scatter from MC-GPU as an `XraySystem` scatter operator: `scatter_op(x_basis, q_attenuated) -> [n_rays, n_exposures, n_energies]`.

    The scatter depends on the volume, not on the line integrals, so the object is given separately:
        model.set_object(k, rho, M, b)          # material class [X, Y, Z], density [X, Y, Z] g/cm^3 (may require grad), world = M (i, j, k) + b
    Rays are the projector's pixels in view order (one rotation).  The simulation is repeated on every forward call unless `cache=True`.
    """

    def __init__(self, views, pairs, n_u, n_v, pitch_u, pitch_v, energies_keV, histories=2e8, mcgpu=None, estimator=None, z_half_mm=None, seed=1, cache=True, exposure=0, e_ref_keV=70.0, step_mm=None):
        super().__init__(); self.views, self.pairs = views, pairs; self.n_u, self.n_v, self.pu, self.pv = n_u, n_v, pitch_u, pitch_v
        self.E = np.asarray(energies_keV, dtype=np.float64); self.histories, self.seed, self.cache, self.exposure, self.z_half_mm, self.step_mm = histories, seed, cache, exposure, z_half_mm, step_mm
        self.mc = mcgpu or MCGPU(); self.estimator = estimator or ScatterFieldEstimator(views, pairs, n_u, n_v); self.tissue = TissueModel(self.E, e_ref_keV)
        self.last = None; self._key = None; self.k = self.rho = None; self.emission_op = self.filter_op = self.basis_materials = None; self._is_calibrated = False; self.calls = 0
        self._mu_tab = None; self._KH = None; self._simkey = None; self._raw = None

    # --- XraySystem interface
    def calibrate_scatter(self, basis_materials, emission_op, filter_op):
        self.basis_materials, self.emission_op, self.filter_op = basis_materials, emission_op, filter_op; self._is_calibrated = True; return self

    def set_object(self, k, rho, M, b):
        self.k, self.rho, self.M, self.b = k, rho, M, b; return self

    def air_spectrum(self, device):
        """photons per ray in air [n_exposures, n_E] (emission after the filter)"""
        q = self.filter_op(self.emission_op(torch.ones(1, 1, len(self.E), device=device)))[0]; return q

    # --- pieces
    def tissue_mu_rho(self, kidx, e_keV):
        if self._mu_tab is None or self._mu_tab.device != kidx.device:
            from ct_laboratory.physics.xray.materials.mu_utils import get_mu
            eg = np.arange(5.0, 150.01, 0.5); self._mu_tab = torch.as_tensor(np.stack([get_mu(c, eg * 1e3, 1.0) for _, c in TISSUES.values()]), dtype=torch.float32, device=kidx.device)
        return self._mu_tab[kidx, ((e_keV - 5.0) / 0.5).round().long().clamp(0, self._mu_tab.shape[1] - 1)]

    def _ebin(self, e_keV):
        de = self.E[1] - self.E[0]; return ((e_keV - (self.E[0] - de / 2)) / de).floor().long().clamp(0, len(self.E) - 1)

    def histograms(self, rec, select=None):
        """log -> raw COUNTS K [n_view, n_u, n_v], H [slot, n_E]"""
        m = rec["view"] >= 0
        if select is not None: m = m & select
        dev = rec["view"].device; nv_ = self.views.shape[0]; K = torch.zeros(nv_ * self.n_u * self.n_v, device=dev); H = torch.zeros(self.estimator.n_slot * len(self.E), device=dev)
        K.index_add_(0, (rec["view"][m] * self.n_u + rec["iu"][m]) * self.n_v + rec["iv"][m], torch.ones(int(m.sum()), device=dev))
        H.index_add_(0, self.estimator.slot[rec["view"][m]] * len(self.E) + self._ebin(rec["e"][m]), torch.ones(int(m.sum()), device=dev))
        return K.reshape(nv_, self.n_u, self.n_v), H.reshape(self.estimator.n_slot, len(self.E))

    @torch.no_grad()
    def _simulate(self, rho):
        key = (id(rho), rho._version)
        if self.cache and self._simkey == key and self._raw is not None: return self._raw              # same object: reuse the log (and its paths) instead of a new run
        self.calls += 1; spec = self.air_spectrum(rho.device)[self.exposure].detach().cpu().numpy()
        self.last = self.mc.run(self.k, rho, self.M, self.b, self.views, self.pairs, self.E, spec, histories=self.histories, seed=self.seed + self.calls - 1, z_half_mm=self.z_half_mm, tag=f"scatter_{id(self) % 100000}")
        K, H = self.histograms(self.last["rec"]); c = self.last["weight"] / self.last["histories_per_source"]; self.last["counts"] = float(K.sum())
        self.last["truncated"] = float((self.last["rec"]["nsc"] > HREC_MAXV).float().mean()); self._raw = (K * c, H * c); self._simkey = key; return self._raw

    def emitted_photons(self, device):
        """photons emitted into the accepted beam per ray-in-air photon [n_view] (pixel solid angle from the view table)"""
        v = self.views.to(device); d = v[:, 3:6] - v[:, 0:3]; r = d.norm(dim=1); cosi = (d * v[:, 12:15]).sum(1).abs() / r; om_pix = self.pu * self.pv * cosi / r ** 2
        return torch.as_tensor(self.last["omega"], dtype=torch.float32, device=device)[self.pairs[:, 0].to(device)] / om_pix

    def probability(self):
        """scattered photons per emitted photon [n_view, n_u, n_v, n_E] (differentiable w.r.t. rho)"""
        return self.estimator(*_MonteCarloCounts.apply(self.rho, self))

    def forward(self, x_basis, q_attenuated=None):
        n_rays = self.views.shape[0] * self.n_u * self.n_v
        if self.rho is None or x_basis.shape[0] != n_rays:                                                # air calibration calls of XraySystem: no object, no scatter
            return torch.zeros_like(q_attenuated) if q_attenuated is not None else torch.zeros(x_basis.shape[0], 1, len(self.E), device=x_basis.device)
        dev = x_basis.device; p = self.probability(); q0 = self.air_spectrum(dev).sum(-1)                 # [n_exposures]
        s = p * self.emitted_photons(dev)[:, None, None, None]                                             # per ray-in-air photon
        return s.reshape(-1, 1, len(self.E)) * q0[None, :, None]
