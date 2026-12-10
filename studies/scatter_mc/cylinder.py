"""Uniform cylinder: reconstructions with a ladder of forward models on high-count simulated data.

Data ("measurement"): exact polyenergetic primary (analytic chord through the cylinder, mu(E) from the elemental composition, no voxels, no
basis fit) + MC-GPU scatter at --high histories, both through the GOS detector model.  Noiseless expected signal (air = 1).

Reconstructions of the density image on a 3 mm slab (all fitted to the same data):
  linear     -log(t) = mu_eff * A rho                     weighted least squares, mu_eff = thin-object effective mu of the model
  mono       t = exp(-mu_eff * A rho)                     Poisson deviance
  poly       t = sum_E w(E) exp(-beta(E) A rho)           Poisson deviance, beta = PE/CS basis fit of soft tissue (the XraySystem model)
  poly_mc    poly + scatter from the low-count MC module (--low histories), re-estimated from the current image every outer iteration
  poly_true  poly + the true (high-count) scatter: best case

  python cylinder.py data      ->  <out>/data.pt
  python cylinder.py recon     ->  <out>/recon.pt, recon.json
"""
import argparse, json, math, os, time
import numpy as np, torch
from ct_laboratory.pipeline.static_ring import RING, ring_views
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
from ct_laboratory.physics.xray.materials import PECSBasis
from ct_laboratory.physics.xray.materials.mu_utils import get_mu
from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, TISSUES, MCGPU, MonteCarloScatterModel
from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem

p = argparse.ArgumentParser(); p.add_argument("stage"); p.add_argument("--out", default="/app/out/cylinder"); p.add_argument("--n_source", type=int, default=200)
p.add_argument("--diam", type=float, default=300.0); p.add_argument("--length", type=float, default=300.0); p.add_argument("--vox", type=float, default=3.0); p.add_argument("--fov", type=float, default=420.0)
p.add_argument("--nz_rec", type=int, default=12); p.add_argument("--kvp", type=float, default=120.0); p.add_argument("--al_mm", type=float, default=2.5); p.add_argument("--gos_mm", type=float, default=0.5)
p.add_argument("--photons", type=float, default=2.3e6); p.add_argument("--high", type=float, default=2e10); p.add_argument("--low", type=float, default=2e8)
p.add_argument("--outer", type=int, default=4); p.add_argument("--gn", type=int, default=6); p.add_argument("--cg", type=int, default=60); p.add_argument("--beta", type=float, default=0.01); p.add_argument("--models", default="linear,mono,poly,poly_mc,poly_true")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; t00 = time.time()
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
E = np.arange(1.0, 121.0, 2.0)                                                     # 2 keV bins, 0-120 keV (MC-GPU tables stop at 120 keV)
SOFT = TISSUES["soft_tissue"][1]; KS = list(TISSUES).index("soft_tissue"); KA = list(TISSUES).index("air")


def setup():
    n = int(round(a.fov / a.vox)); nz = int(round((a.length + 30) / a.vox)); v = a.vox
    M = torch.diag(torch.tensor([v, v, v])); b_mc = torch.tensor([-(n - 1) / 2 * v, -(n - 1) / 2 * v, -(nz - 1) / 2 * v]); b_rec = torch.tensor([-(n - 1) / 2 * v, -(n - 1) / 2 * v, -(a.nz_rec - 1) / 2 * v])
    views, pairs = ring_views(a.n_source, RING, dev); P = VoxelProjector3D(n, n, a.nz_rec, M, b_rec, views, device=dev, backend="cuda", cache="column")
    Et = torch.as_tensor(E, dtype=torch.float32, device=dev); src = SpekpyXraySource(kvp=a.kvp, dk=2.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, a.al_mm).to(dev)
    basis = PECSBasis(E).to(dev)
    mc = MonteCarloScatterModel(views, pairs, RING["n_u"], RING["n_v"], RING["pitch_u"], RING["pitch_v"], E, histories=a.low, mcgpu=MCGPU(work=os.path.join(a.out, "mc")))
    sysm = XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, a.gos_mm).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=mc, target_counts=a.photons).to(dev)
    with torch.no_grad():
        q_air = sysm.filter_op(sysm.emission_op(torch.ones(1, 1, len(E), device=dev)))[0, 0]                          # photons per ray in air [E]
        w = sysm.detector_op(sysm.interaction_op(torch.diag(q_air)[:, None, :])).reshape(-1)                            # signal per energy bin, sum = y_air = 1
    spec = q_air.cpu().numpy(); tissue = TissueModel(E); coef, res = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=spec)
    beta = torch.as_tensor(coef[KS] @ basis.Q.cpu().numpy().T, dtype=torch.float32, device=dev)                       # model mu / rho of soft tissue [E], 1/mm per g/cm3
    mu_true = torch.as_tensor(get_mu(SOFT, E * 1e3, 1.0), dtype=torch.float32, device=dev)                            # exact mu / rho [E]
    log("basis-fit residual soft tissue", float(res[KS]), "| w sum", float(w.sum()), "| mu_eff model", float((w * beta).sum()), "exact", float((w * mu_true).sum()))
    X, Y, Z = torch.meshgrid(*[(torch.arange(m, device=dev) - (m - 1) / 2) * v for m in (n, n, nz)], indexing="ij")
    inside = (X ** 2 + Y ** 2 <= (a.diam / 2) ** 2) & (Z.abs() <= a.length / 2)
    k_mc = torch.where(inside, KS, KA).to(torch.uint8); rho_mc = torch.where(inside, 1.0, 0.0012).float()
    return dict(n=n, nz=nz, M=M, b_mc=b_mc, b_rec=b_rec, views=views, pairs=pairs, P=P, mc=mc, sysm=sysm, q_air=q_air, w=w, beta=beta, mu_true=mu_true, k_mc=k_mc, rho_mc=rho_mc)


def chords(views, R):
    """exact chord length (mm) of every ray through the infinite cylinder x^2 + y^2 <= R^2 -> [n_view * n_u * n_v]"""
    nu, nv = RING["n_u"], RING["n_v"]; S, C, U, V = views[:, 0:3], views[:, 3:6], views[:, 6:9], views[:, 9:12]; pu, pv = views[:, 15:16], views[:, 16:17]
    iu = (torch.arange(nu, device=dev) - (nu - 1) / 2).float(); iv = (torch.arange(nv, device=dev) - (nv - 1) / 2).float()
    D = C[:, None, None] + (iu[None, :, None, None] * pu[:, None, None]) * U[:, None, None] + (iv[None, None, :, None] * pv[:, None, None]) * V[:, None, None]   # pixel centres [view, u, v, 3]
    d = D - S[:, None, None]; s = S[:, None, None].expand_as(d); A = d[..., 0] ** 2 + d[..., 1] ** 2; B = 2 * (s[..., 0] * d[..., 0] + s[..., 1] * d[..., 1]); Cc = s[..., 0] ** 2 + s[..., 1] ** 2 - R ** 2
    disc = (B ** 2 - 4 * A * Cc).clamp_min(0); dt = (disc.sqrt() / A).clamp(0, 1); return (dt * d.norm(dim=-1)).reshape(-1)


def signal(s, q):
    """photons [rays, E] -> detected signal (air = 1), chunked"""
    out = []
    for c in range(0, q.shape[0], 1 << 20): out.append(s["sysm"].detector_op(s["sysm"].interaction_op(q[c:c + (1 << 20)][:, None])).reshape(-1))
    return torch.cat(out)


def scatter_field(mc, K, H, light=False):
    """mean counts per emitted photon -> scatter photons per ray [rays, E] (light = the reference smoothing only)"""
    est = mc.estimator; keep = (est.sigma_source, est.sigma_u, est.sigma_v)
    if light: est.sigma_source, est.sigma_u, est.sigma_v = keep[0] * 0.25, 4.0, 2.0
    pr = est(K, H); est.sigma_source, est.sigma_u, est.sigma_v = keep
    return (pr * mc.emitted_photons(K.device)[:, None, None, None]).reshape(-1, len(E)) * float(mc.air_spectrum(K.device).sum())


def data():
    s = setup(); mc = s["mc"]; mc.set_object(s["k_mc"], s["rho_mc"], s["M"], s["b_mc"])
    L = chords(s["views"], a.diam / 2); qp = s["q_air"][None] * torch.exp(-L[:, None] * s["mu_true"][None]); yp = signal(s, qp)
    # check: analytic chords vs the voxel projector on a 0.5 mm supersampled cylinder in the reconstruction slab
    sub = 6; n = s["n"]; g = (torch.arange(n * sub, device=dev) - (n * sub - 1) / 2) * a.vox / sub; Xs, Ys = torch.meshgrid(g, g, indexing="ij")
    frac = ((Xs ** 2 + Ys ** 2 <= (a.diam / 2) ** 2).float().reshape(n, sub, n, sub).mean((1, 3)))[..., None].expand(n, n, a.nz_rec).contiguous()
    Lv = s["P"].forward_project(frac).reshape(-1); m = L > 10; chk = dict(ratio_sum=float(Lv[m].sum() / L[m].sum()), rel_rms=float(((Lv[m] - L[m]) / L[m]).pow(2).mean().sqrt()), max_chord=float(L.max()))
    log("analytic chord vs voxel projector:", chk)
    nrun = max(1, int(round(a.high / 1e9))); Ks = Hs = None; t0 = time.time()
    for r in range(nrun):
        mc.histories, mc.seed, mc.calls, mc._simkey = a.high / nrun, 1001 + r, 0, None; K, H = mc._simulate(s["rho_mc"])
        Ks = K.clone() if Ks is None else Ks + K; Hs = H.clone() if Hs is None else Hs + H
        if r % 5 == 0: log(f"reference run {r + 1}/{nrun}: {mc.last['detected']} scattered photons, truncated {mc.last['truncated']:.4f}, {time.time() - t0:.0f} s")
    Ks, Hs = Ks / nrun, Hs / nrun; sq = scatter_field(mc, Ks, Hs, light=True); ys = signal(s, sq); y = yp + ys
    lit = L > 0; log("data: primary min", float(yp.min()), "| scatter/primary in the object: mean", float((ys[lit] / yp[lit]).mean()), "median", float((ys[lit] / yp[lit]).median()), "max", float((ys[lit] / yp[lit]).max()))
    torch.save(dict(y=y.cpu(), yp=yp.cpu(), ys=ys.cpu(), L=L.cpu(), Ks=Ks.cpu(), Hs=Hs.cpu(), omega=mc.last["omega"], chk=chk, args=vars(a)), os.path.join(a.out, "data.pt")); log("data done")


def recon():
    s = setup(); mc, P = s["mc"], s["P"]; d = torch.load(os.path.join(a.out, "data.pt"), weights_only=False); y = d["y"].to(dev); ys_true = d["ys"].to(dev); n, nz = s["n"], s["nz"]
    w, beta = s["w"], s["beta"]; mu_eff = float((w * beta).sum()); out = dict(args=vars(a), mu_eff=mu_eff); imgs = {}; lmeas = -torch.log(y)
    mid = nz // 2; z0 = mid - a.nz_rec // 2; v = a.vox
    # geometry factors (accepted solid angle per source) of the data run, needed before the first scatter field is formed
    mc.set_object(s["k_mc"], s["rho_mc"], s["M"], s["b_mc"]); mc.last = dict(omega=d["omega"])

    def A(rho): return P.forward_project(rho.contiguous()).reshape(-1)

    def At(g): return P.back_project(g.reshape(-1).contiguous()).reshape(n, n, a.nz_rec)

    def Rop(x):                                                                                        # quadratic roughness: sum of D_d^T D_d over x, y, z
        out = torch.zeros_like(x)
        for dim in range(3):
            dx = torch.diff(x, dim=dim); out.narrow(dim, 0, x.shape[dim] - 1).sub_(dx); out.narrow(dim, 1, x.shape[dim] - 1).add_(dx)
        return out

    def wls(rho, W, target, iters):
        """preconditioned CG on (A'WA + beta R) rho = A'W target, warm start"""
        dg = At(W * A(torch.ones_like(rho))); bet = a.beta * float(dg[dg > 0].median()); Minv = 1.0 / (dg + 6 * bet).clamp_min(1e-6 * float(dg.max()))
        H = lambda x: At(W * A(x)) + bet * Rop(x); r = At(W * target) - H(rho); z = Minv * r; pp = z.clone(); rz = (r * z).sum()
        for _ in range(iters):
            Hp = H(pp); al = rz / (pp * Hp).sum(); rho = rho + al * pp; r = r - al * Hp; z = Minv * r; rz2 = (r * z).sum(); pp = z + (rz2 / rz) * pp; rz = rz2
        return rho

    def fwd(model, m):
        if model == "mono": f = torch.exp(-mu_eff * m); return f, -mu_eff * f
        f = torch.zeros_like(m); g = torch.zeros_like(m)
        for e in range(len(E)): x = w[e] * torch.exp(-beta[e] * m); f += x; g -= beta[e] * x
        return f, g

    def fit(model, rho0, ys=None, gn=a.gn, iters=a.cg):
        """linear: one weighted least-squares solve on -log(y).  mono / poly: Gauss-Newton on the Poisson likelihood (+ scatter ys), CG inner solves"""
        if model == "linear": return wls(rho0, y * mu_eff ** 2, lmeas / mu_eff, iters * gn)
        rho = rho0.clone(); sx = 0 if ys is None else ys
        for _ in range(gn):
            m = A(rho).clamp_min(0); f, g = fwd(model, m); f = f + sx
            rho = wls(rho, g ** 2 / f, m + (y - f) / g, iters)
        return rho

    def extend(rho):
        """reconstructed slab -> MC grid: slab in the middle, its end slices continued over the rest of the grid; class from density"""
        zr = (torch.arange(a.nz_rec, device=dev) - (a.nz_rec - 1) / 2) * v; good = torch.nonzero(zr.abs() <= 6.0)[:, 0]; g0, g1 = int(good[0]), int(good[-1])   # slices the cone samples well
        rr = rho.clamp(0, 2.0) * (r2 < (a.fov / 2 - 10) ** 2)[..., None]                                                              # no density outside the scanned field
        r = torch.empty(n, n, nz, device=dev); zz = (torch.arange(nz, device=dev) - z0).clamp(g0, g1); r[:] = rr[:, :, zz]
        k = torch.where(r > 0.3, KS, KA).to(torch.uint8); return k, torch.where(r > 0.3, r, torch.full_like(r, 0.0012))

    X, Y = torch.meshgrid(*[(torch.arange(n, device=dev) - (n - 1) / 2) * v] * 2, indexing="ij"); r2 = X ** 2 + Y ** 2
    rho0 = torch.zeros(n, n, a.nz_rec, device=dev); t0 = time.time()
    lin = fit("linear", rho0); imgs["linear"] = lin; log("linear", time.time() - t0)
    models = a.models.split(",")
    if "mono" in models: imgs["mono"] = fit("mono", lin); log("mono", time.time() - t0)
    if "poly" in models or "poly_mc" in models: imgs["poly"] = fit("poly", lin); log("poly", time.time() - t0)
    if "poly_true" in models: imgs["poly_true"] = fit("poly", imgs["poly"], ys_true); log("poly_true", time.time() - t0)
    if "poly_mc" in models:
        rho = imgs["poly"]; hist = []
        for o in range(a.outer):
            k, r = extend(rho); mc.set_object(k, r, s["M"], s["b_mc"]); mc.histories, mc.seed, mc.calls, mc._simkey = a.low, 1 + o, 0, None
            K, H = mc._simulate(r)
            if o == 0:
                rec = mc.last["rec"]; half = torch.arange(len(rec["view"]), device=dev) % 2 == 0; KA_, _ = mc.histograms(rec, half); KB_, _ = mc.histograms(rec, ~half)
                cv = mc.estimator.select(KA_, KB_, set_best=False); mc.estimator.sigma_source, mc.estimator.sigma_u, mc.estimator.sigma_v = cv[0][:3]; out["bandwidths"] = cv[0][:3]; log("held-out bandwidths", cv[0][:3])
            ys = signal(s, scatter_field(mc, K, H)); err = float((ys - ys_true).pow(2).mean().sqrt() / ys_true.mean())
            log("outer", o, "MC", mc.last["seconds"], "s"); rho = fit("poly", rho, ys, gn=3); hist.append(dict(outer=o, scatter_rel_rms=err, scatter_mean_ratio=float(ys.sum() / ys_true.sum()), mc_seconds=mc.last["seconds"])); log("poly_mc outer", hist[-1], time.time() - t0)
            imgs[f"poly_mc_{o}"] = rho
        imgs["poly_mc"] = rho; out["poly_mc_history"] = hist
    # metrics on the central slices, r < 140 mm
    R = a.diam / 2
    zc = slice(a.nz_rec // 2 - 1, a.nz_rec // 2 + 1); out["metrics"] = {}
    for kname, img in imgs.items():
        dens = img[:, :, zc].mean(-1)                                                               # density g/cm3 (linear / mono: mu / mu_eff)
        c = float(dens[r2 < 30 ** 2].mean()); e = float(dens[(r2 > (R - 30) ** 2) & (r2 < (R - 10) ** 2)].mean()); body = r2 < (R - 10) ** 2
        out["metrics"][kname] = dict(centre=c, edge=e, cupping_pct=100 * (e - c) / e, mean=float(dens[body].mean()), rmse=float((dens[body] - 1.0).pow(2).mean().sqrt()), hu_centre=1000 * (c - 1.0), hu_edge=1000 * (e - 1.0))
        log(kname, out["metrics"][kname])
    torch.save(dict(imgs={k: v_.cpu() for k, v_ in imgs.items()}, y=y.cpu(), ys_true=ys_true.cpu(), out=out, vox=v, diam=a.diam), os.path.join(a.out, "recon.pt"))
    json.dump(out, open(os.path.join(a.out, "recon.json"), "w"), indent=1, default=float); log("recon done")


dict(data=data, recon=recon)[a.stage]()
