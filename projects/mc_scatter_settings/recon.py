"""One rotation, one patient: reconstruction with Monte Carlo scatter inside the measurement model.

Data: polyenergetic primary + pooled high-count Monte Carlo scatter of the pilot (runs.pt), expected signal, air = 1, no noise.
Reconstructions:
  fbp        ramp FBP of -log(y), HU against the effective attenuation of water for this spectrum
  poly       density image under the polyenergetic model, no scatter term           (Gauss-Newton, Poisson weights, CG inner solves)
  poly_mc    poly + scatter simulated by low-count MC-GPU from the CURRENT image, smoothed, re-estimated every outer iteration
  poly_true  poly + the scatter that is in the data (best case)
The tissue class of a voxel is set from the current image by HU thresholds; outside the reconstructed slab the Monte Carlo object repeats the slab.
    python recon.py --prep prep.pt --runs OUT/runs.pt --out OUT2"""
import argparse, json, os, time
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument("--prep", default="prep.pt"); p.add_argument("--runs", default="out/runs.pt"); p.add_argument("--out", default="recon"); p.add_argument("--hist", type=float, default=2e8)
p.add_argument("--nz_rec", type=int, default=12); p.add_argument("--outer", type=int, default=4); p.add_argument("--gn", type=int, default=8); p.add_argument("--cg", type=int, default=60); p.add_argument("--beta", type=float, default=3e-4)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; E = np.arange(0.5, 150, 1.0); t00 = time.time(); TM = {}
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
from ct_laboratory.pipeline.static_ring import RING, ring_views
from ct_laboratory.pipeline.generative import RampFBP
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
from ct_laboratory.physics.xray.materials import PECSBasis
from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, TISSUES, MCGPU, MonteCarloScatterModel
from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem

d = torch.load(a.runs, weights_only=False); pr = torch.load(a.prep, weights_only=False); hu_t = pr["hu"].to(dev).float(); lab = None if pr["lab"] is None else pr["lab"].to(dev).long(); n, _, nz = hu_t.shape; v = pr["vox"]; ns = d["args"]["n_source"]
tissue = TissueModel(E); k_t, rho_t = tissue.classify(hu_t, lab, pr["names"]); M = torch.diag(torch.tensor([v, v, v])); b_mc = torch.tensor([-(n - 1) / 2 * v, -(n - 1) / 2 * v, -(nz - 1) / 2 * v]); z0 = nz // 2 - a.nz_rec // 2
b_rec = torch.tensor([-(n - 1) / 2 * v, -(n - 1) / 2 * v, -(a.nz_rec - 1) / 2 * v]); views, pairs = ring_views(ns, RING, dev); P = VoxelProjector3D(n, n, a.nz_rec, M, b_rec, views, device=dev, backend="cuda", cache="column")
Et = torch.as_tensor(E, dtype=torch.float32, device=dev); src = SpekpyXraySource(kvp=d["args"]["kvp"], dk=1.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, d["args"]["al_mm"]).to(dev); basis = PECSBasis(E).to(dev)
mc = MonteCarloScatterModel(views, pairs, RING["n_u"], RING["n_v"], RING["pitch_u"], RING["pitch_v"], E, histories=a.hist, mcgpu=MCGPU(work=os.path.join(a.out, "mc")))
sysm = XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, d["args"]["gos_mm"]).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=mc, target_counts=d["args"]["photons"]).to(dev)
resp = d["resp"].to(dev); q_air = d["q_air"].to(dev); w = q_air * resp; n_air = float(d["n_air"]); Q = basis.Q.float().to(dev); coef, _ = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=q_air.cpu().numpy()); C = torch.as_tensor(coef, dtype=torch.float32, device=dev)
mu_eff = torch.as_tensor(tissue.mu_rho, dtype=torch.float32, device=dev) @ (w / w.sum()); mu_eff_w = float(mu_eff[list(TISSUES).index("water")]); mrr = torch.as_tensor(tissue.mu_rho_ref, dtype=torch.float32, device=dev)
log("w sum", float(w.sum()), "| effective mu of water", mu_eff_w)

def A(x): return P.forward_project(x.contiguous()).reshape(-1)
def At(g): return P.back_project(g.reshape(-1).contiguous()).reshape(n, n, a.nz_rec)
def model(k, rho):
    """-> primary signal f, d f / d m_b for the two basis line integrals"""
    m = [A(rho * C[:, b][k.long()]) for b in range(2)]; f = torch.zeros_like(m[0]); g = [torch.zeros_like(f), torch.zeros_like(f)]
    for e in range(len(E)):
        if float(w[e]) == 0: continue
        x = w[e] * torch.exp(-(Q[e, 0] * m[0] + Q[e, 1] * m[1])); f += x; g[0] -= Q[e, 0] * x; g[1] -= Q[e, 1] * x
    return f, g
def hu_eff(k, rho): return 1000 * (rho * mu_eff[k.long()] / mu_eff_w - 1)
def reclass(k, rho):
    """class from the current image (HU at the reference energy), attenuation at the reference energy unchanged"""
    hu = 1000 * (rho * mrr[k.long()] / tissue.mu_w_ref - 1); return tissue.classify(hu)
def Rop(x):
    out = torch.zeros_like(x)
    for dim in range(3): dx = torch.diff(x, dim=dim); out.narrow(dim, 0, x.shape[dim] - 1).sub_(dx); out.narrow(dim, 1, x.shape[dim] - 1).add_(dx)
    return out
def fit(k, rho, ys, gn):
    for _ in range(gn):
        f, g = model(k, rho); c = [C[:, b][k.long()] for b in range(2)]; ft = (f + ys).clamp_min(1e-9); W = 1.0 / ft; r = y - ft
        J = lambda x: g[0] * A(c[0] * x) + g[1] * A(c[1] * x); Jt = lambda u: c[0] * At(g[0] * u) + c[1] * At(g[1] * u)
        dg = Jt(W * J(torch.ones_like(rho))); bet = a.beta * float(dg[dg > 0].median()); Minv = 1.0 / (dg + 6 * bet).clamp_min(1e-6 * float(dg.max())); H = lambda x: Jt(W * J(x)) + bet * Rop(x)
        x = torch.zeros_like(rho); res = Jt(W * r) - bet * Rop(rho); z = Minv * res; pp = z.clone(); rz = (res * z).sum()
        for _ in range(a.cg):
            Hp = H(pp); al = rz / (pp * Hp).sum(); x = x + al * pp; res = res - al * Hp; z = Minv * res; rz2 = (res * z).sum(); pp = z + (rz2 / rz) * pp; rz = rz2
        rho = (rho + x).clamp_min(0.0012); k, rho = reclass(k, rho)
    return k, rho
X, Y = torch.meshgrid(*[(torch.arange(n, device=dev) - (n - 1) / 2) * v] * 2, indexing="ij"); r2 = X ** 2 + Y ** 2
def extend(k, rho):
    zr = (torch.arange(a.nz_rec, device=dev) - (a.nz_rec - 1) / 2) * v; good = torch.nonzero(zr.abs() <= 6.0)[:, 0]; g0, g1 = int(good[0]), int(good[-1]); zz = (torch.arange(nz, device=dev) - z0).clamp(g0, g1)
    r = torch.where((r2 < 195.0 ** 2)[..., None], rho, torch.full_like(rho, 0.0012))[:, :, zz].contiguous(); kk = torch.where((r2 < 195.0 ** 2)[..., None], k, torch.zeros_like(k))[:, :, zz].contiguous(); return kk, r

# --- data
est = mc.estimator; sig = lambda sd, su, sv: (sd / 360.0 * ns, su, sv); Pl = d["pools"]; Rall = sum(Pl[q]["R"] for q in Pl).to(dev); hall = sum(Pl[q]["hps"] for q in Pl); em = d["em"].to(dev)
ys_true = (est.field(Rall / hall, sig(1.8, 6.0, 4.0)) * (em * n_air)[:, None, None]).reshape(-1); yp = d["prim_y"].to(dev).reshape(-1); y = yp + ys_true
ks, rs = k_t[:, :, z0:z0 + a.nz_rec].contiguous(), rho_t[:, :, z0:z0 + a.nz_rec].contiguous(); f, _ = model(ks, rs); chk = float(((f - yp) / yp).pow(2).mean().sqrt()); log("model on the true slab vs data primary: relative rms", chk)
zc = slice(a.nz_rec // 2 - 1, a.nz_rec // 2 + 1); truth = hu_eff(ks, rs)[:, :, zc].mean(-1); body = truth > -500; soft = (truth > -20) & (truth < 100); soft = -torch.nn.functional.max_pool2d(-soft.float()[None, None], 5, 1, 2)[0, 0] > 0.5;  out = dict(args=vars(a), model_check=chk, metrics={}); imgs = dict(truth=truth.cpu())
def metric(name, im):
    e = im - truth; out["metrics"][name] = dict(rms_body=float(e[body].pow(2).mean().sqrt()), mean_soft=float(e[soft].mean()), rms_soft=float(e[soft].pow(2).mean().sqrt()), mean_lung=float(e[(truth < -500) & (r2 < 150 ** 2) & (truth > -990)].mean())); imgs[name] = im.cpu(); log(name, out["metrics"][name])

bray = yp < 0.5
def sc_err(ys): e = ((ys - ys_true) / (yp + ys_true))[bray]; return dict(rel_rms=float((ys - ys_true).pow(2).mean().sqrt() / ys_true.mean()), mean_ratio=float(ys.sum() / ys_true.sum()), body_ratio=float(ys[bray].sum() / ys_true[bray].sum()), line_integral_rms=float(e.pow(2).mean().sqrt()), line_integral_mean=float(e.mean()))
# --- naive FBP (its own 0.75 mm grid, averaged to 3 mm for the numbers)
t = time.time(); R_ = RampFBP(n_source=ns); R_.prepare(1, dev)
def fbp(yy): xh = R_.sample((-torch.log(yy)).reshape(1, -1))[:, :, 0]; return 1000 * (R_.mu_water * (1 + xh / 1000) / mu_eff_w - 1)
x_f = fbp(y); x_fp = fbp(yp); TM["fbp_s"] = time.time() - t; imgs["fbp_full"] = x_f.cpu(); imgs["fbp_primary_only_full"] = x_fp.cpu(); imgs["fbp_dx"] = R_.dx
def to3(x):                                                                                               # 512 x 0.75 mm -> 140 x 3 mm (area average)
    pad = int(round((n * v - x.shape[0] * R_.dx) / 2 / R_.dx)); xp = torch.nn.functional.pad(x[None, None], (pad, pad, pad, pad), value=float("nan")); return torch.nn.functional.avg_pool2d(xp, 4)[0, 0]
f3 = to3(x_f); f3p = to3(x_fp); ok = torch.isfinite(f3); f3 = torch.where(ok, f3, torch.full_like(f3, -1000.0)); f3p = torch.where(ok, f3p, torch.full_like(f3p, -1000.0)); body &= ok; soft &= ok
metric("fbp", f3); metric("fbp_of_primary_only", f3p); R_.release(); del R_; torch.cuda.empty_cache()

# --- model-based
hu0 = (1000 * ((1 + f3 / 1000).clamp_min(0) * mu_eff_w / tissue.mu_w_ref) - 1000)[..., None].expand(n, n, a.nz_rec).contiguous(); k0, r0 = tissue.classify(hu0)   # start: FBP image in every slice of the slab
t = time.time(); kp, rp = fit(k0, r0, 0.0, a.gn); TM["poly_s"] = time.time() - t; metric("poly", hu_eff(kp, rp)[:, :, zc].mean(-1))
t = time.time(); kt_, rt_ = fit(kp, rp, ys_true, a.gn); TM["poly_true_s"] = time.time() - t; metric("poly_true", hu_eff(kt_, rt_)[:, :, zc].mean(-1))
kk, rr = extend(ks, rs); mc.set_object(kk, rr, M, b_mc); mc.seed, mc.calls, mc._simkey = 21, 0, None; K, H = mc._simulate(rr); ys = ((est(K, H) * mc.emitted_photons(dev)[:, None, None, None]) @ resp).reshape(-1) * n_air
out["scatter_from_true_slab_repeated"] = sc_err(ys); log("scatter from the TRUE slab repeated along z (default bandwidths)", out["scatter_from_true_slab_repeated"])
t = time.time(); k, rho = kp, rp; hist = []
for o in range(a.outer):
    kk, rr = extend(k, rho); mc.set_object(kk, rr, M, b_mc); mc.histories, mc.seed, mc.calls, mc._simkey = a.hist, 1 + o, 0, None; K, H = mc._simulate(rr)
    if o == 0:
        rec = mc.last["rec"]; half = torch.arange(len(rec["view"]), device=dev) % 2 == 0; Ka, _ = mc.histograms(rec, half); Kb, _ = mc.histograms(rec, ~half); cv = est.select(Ka, Kb, set_best=False); est.sigma_source, est.sigma_u, est.sigma_v = cv[0][:3]; out["bandwidths"] = [float(q) for q in cv[0][:3]]; log("held-out bandwidths", out["bandwidths"])
    ys = ((est(K, H) * mc.emitted_photons(dev)[:, None, None, None]) @ resp).reshape(-1) * n_air; sc = dict(outer=o, mc_seconds=float(mc.last["seconds"]), **sc_err(ys))
    k, rho = fit(k, rho, ys, 3); im = hu_eff(k, rho)[:, :, zc].mean(-1); e = im - truth; sc.update(rms_body=float(e[body].pow(2).mean().sqrt()), mean_soft=float(e[soft].mean()), elapsed=time.time() - t); hist.append(sc); log("outer", sc); imgs[f"poly_mc_{o}"] = im.cpu()
TM["poly_mc_s"] = time.time() - t; metric("poly_mc", im); out["poly_mc_history"] = hist; imgs["scatter_est"] = ys.reshape(-1, 32, 32)[:30].cpu(); imgs["scatter_true"] = ys_true.reshape(-1, 32, 32)[:30].cpu()

# --- how much of the likelihood gradient goes through the scatter term (same paths, score function), at the scatter-free image
kk, rr = extend(kp, rp); rr = rr.clone().requires_grad_(True); mc.set_object(kk, rr, M, b_mc); mc.seed, mc.calls, mc._simkey = 11, 0, None; t = time.time()
ysg = ((mc.probability() * mc.emitted_photons(dev)[:, None, None, None]) @ resp).reshape(-1) * n_air; f, g = model(kp, rp); gf = -(y - f - ysg.detach()) / (f + ysg.detach()); (ysg * gf).sum().backward(); TM["scatter_gradient_s"] = time.time() - t
c = [C[:, b][kp.long()] for b in range(2)]; gp = c[0] * At(g[0] * gf) + c[1] * At(g[1] * gf); gs = rr.grad[:, :, z0:z0 + a.nz_rec]; m3 = (r2 < 150 ** 2)[..., None].expand_as(gp) & (torch.arange(a.nz_rec, device=dev).sub((a.nz_rec - 1) / 2).abs() < 1.5)
out["gradient"] = dict(primary_norm=float(gp[m3].norm()), scatter_norm=float(gs[m3].norm()), ratio=float(gs[m3].norm() / gp[m3].norm()), cosine=float((gs[m3] * gp[m3]).sum() / gs[m3].norm() / gp[m3].norm())); log("gradient through scatter vs primary", out["gradient"])
out["seconds"] = TM; log(TM); torch.save(imgs, os.path.join(a.out, "recon.pt"))
with open(os.path.join(a.out, "recon.json"), "w") as fh: json.dump(out, fh, indent=1, default=float)
log("done")
