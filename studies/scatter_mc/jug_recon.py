"""Water jug 10-29, measured data: reconstructions with and without the MC scatter correction (same solver, penalty and rays).

Water-equivalent density on the pipeline's 600 mm / 256 grid from the rotations in jug_data.pt.  One rotation = one slice of table travel, so one
projector on a slice window serves every rotation.
  linear    -log y = mu_eff * A rho                          weighted least squares
  poly      y = sum_E w(E) exp(-mu_water(E) A rho)           Gauss-Newton on the Poisson likelihood
  poly_mc   poly + MC object scatter (jug_model.py --save_scatter: MC-GPU on water inside the jug outline, calibrated ring)
  poly_mc_c poly_mc + a constant background of --const (fraction of air): a sensitivity test, not a correction
  sim_*     self-test: the same solver and rays on a simulated water jug with the same MC scatter

  python jug_recon.py --dir <dir with jug_data.pt and jug_model.pt>
"""
import argparse, json, os, time
import numpy as np, torch
from scipy import ndimage
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D, make_views
from ct_laboratory.physics.xray.materials.mu_utils import get_mu
p = argparse.ArgumentParser(); p.add_argument("--dir", required=True); p.add_argument("--gn", type=int, default=4); p.add_argument("--cg", type=int, default=40); p.add_argument("--beta", type=float, default=0.02); p.add_argument("--j0", type=int, default=6); p.add_argument("--nw", type=int, default=34); p.add_argument("--const", type=float, default=0.01, help="constant background of poly_mc_c, fraction of air")
a = p.parse_args(); dev = "cuda"; t00 = time.time()
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
import spekpy
E = np.arange(1.0, 131.0, 2.0); s_ = spekpy.Spek(kvp=120.0, dk=0.5); s_.filter("Al", 2.5); kk, ff = s_.get_spectrum(); q = np.histogram(kk, bins=np.arange(0.0, 132.0, 2.0), weights=ff)[0]
D = E * (1 - np.exp(-get_mu({"Gd": 0.8302, "O": 0.0845, "S": 0.0853}, E * 1e3, 7.32) * 0.5)); w = q * D / (q * D).sum(); m_ = w > 0; w = torch.as_tensor(w[m_], dtype=torch.float32, device=dev); mu = torch.as_tensor(get_mu({"H": 0.111894, "O": 0.888106}, E * 1e3, 1.0)[m_], dtype=torch.float32, device=dev); mu_eff = float((w * mu).sum())
d = torch.load(os.path.join(a.dir, "jug_data.pt"), weights_only=False); jm = torch.load(os.path.join(a.dir, "jug_model.pt"), weights_only=False); B = d["level"]["box"]; nx, vox, dz = B["nx"], B["vox"], B["dz"]; rots = list(d["rots"]); R = len(rots); assert abs(dz - d["dz_rot"]) < 1e-4
nvw = len(d["view_source"]); views, _ = make_views(d["S"], d["C"], d["U"], d["V"], d["pitch_u"], d["pitch_v"], d["n_u"], d["n_v"], pairs=torch.stack([torch.arange(nvw)] * 2, 1), device=dev)
P = VoxelProjector3D(nx, nx, a.nw, torch.diag(torch.tensor([vox, vox, dz])), torch.tensor([-(nx // 2) * vox, -(nx // 2) * vox, B["z0"] + a.j0 * dz]), views, device=dev, backend="cuda", cache="column")
zlo = rots[0] + a.j0; nz = rots[-1] - rots[0] + a.nw; X = (torch.arange(nx, device=dev) - nx // 2) * vox; fov = ((X[:, None] ** 2 + X[None] ** 2) < 298 ** 2).float()[..., None]
lm = d["l"].float().to(dev); W0 = d["w"].to(dev).float(); ok = torch.isfinite(lm); W0 = W0 * ok; lm = torch.where(ok, lm, torch.zeros_like(lm)); y = torch.exp(-lm); ys = torch.stack([jm["ys"][(r, "N")] for r in rots]).to(dev)
log("rotations", rots, "| slab", nz, "slices from", zlo, "| valid rays", float(W0.mean()), "| mu_eff", mu_eff, "| MC scatter mean", float(ys.mean()))
def A(x): return torch.stack([P.forward_project((x * fov)[:, :, i:i + a.nw].contiguous()).reshape(-1) for i in range(R)])
def At(g):
    o = torch.zeros(nx, nx, nz, device=dev)
    for i in range(R): o[:, :, i:i + a.nw] += P.back_project(g[i].contiguous()).reshape(nx, nx, a.nw)
    return o * fov
def Rop(x):
    o = torch.zeros_like(x)
    for dim in range(3):
        dx = torch.diff(x, dim=dim); o.narrow(dim, 0, x.shape[dim] - 1).sub_(dx); o.narrow(dim, 1, x.shape[dim] - 1).add_(dx)
    return o
Aone = A(torch.ones(nx, nx, nz, device=dev))
bet = a.beta * float((lambda g: g[g > 0].median())(At(W0 * y * mu_eff ** 2 * Aone))); log("penalty weight", bet, "(same for every model)")
def wls(rho, W, t, iters):
    dg = At(W * Aone); Mi = 1 / (dg + 6 * bet); H = lambda x: At(W * A(x)) + bet * Rop(x); r = At(W * t) - H(rho); z = Mi * r; pp = z.clone(); rz = (r * z).sum(); rz0 = float(rz)
    for _ in range(iters): Hp = H(pp); al = rz / (pp * Hp).sum(); rho = rho + al * pp; r = r - al * Hp; z = Mi * r; r2 = (r * z).sum(); pp = z + r2 / rz * pp; rz = r2
    return rho, (float(rz) / rz0) ** 0.5
def fwd(m):
    f = torch.zeros_like(m); g = torch.zeros_like(m)
    for e in range(len(w)): x = w[e] * torch.exp(-mu[e] * m); f += x; g -= mu[e] * x
    return f, g
def poly(rho, sc, gn=a.gn):
    for j in range(gn): m = A(rho).clamp_min(0); f, g = fwd(m); f = f + sc; prev = rho; rho, rr = wls(rho, W0 * g ** 2 / f, m + (y - f) / g, a.cg); log(f"   GN {j}: cg residual {rr:.1e}, change in water {float((rho - prev)[jin].abs().mean()):.4f}")
    return rho
# regions: jug outline eroded by ~12 mm; slices every rotation sees well = centre of the slab
jug = jm["jug"].numpy()[:, :, zlo:zlo + nz]; c = nz // 2; zs = slice(c - 2, c + 3); J = jug[:, :, c]; dist = ndimage.distance_transform_edt(J) * vox; inn = torch.as_tensor(dist > 12, device=dev); cen = torch.as_tensor(dist > 0.8 * dist.max(), device=dev); edge = torch.as_tensor((dist > 12) & (dist < 27), device=dev); jin = torch.zeros(nx, nx, nz, dtype=torch.bool, device=dev); jin[:, :, zs] = inn[..., None]
log("jug: max depth", dist.max(), "mm, area per slice (min, max over the slab)", int(jug.sum((0, 1)).min()), int(jug.sum((0, 1)).max()), "| slice", zlo + c)
def met(x): s = x[:, :, zs].mean(-1); h = lambda m: 1000 * (float(s[m].mean()) - 1); return dict(mean=h(inn), centre=h(cen), edge=h(edge), edge_minus_centre=h(edge) - h(cen), sd=1000 * float(s[inn].std()))
im, out = {}, dict(args=vars(a), rots=rots, slice=zlo + c, metrics={}, resid={})
truth = torch.as_tensor(jug, device=dev).float(); Lw = A(truth); lb = [20, 60, 100, 140, 180, 220, 260]
def resid(x, sc): f = fwd(A(x).clamp_min(0))[0] + sc; e = lm + torch.log(f); return [float(e[(W0 > 0) & (Lw >= u) & (Lw < v)].mean()) for u, v in zip(lb[:-1], lb[1:])]
z0_ = torch.zeros(nx, nx, nz, device=dev)
# self-test: simulated water jug + the same MC scatter on the same rays, reconstructed without and with the scatter term (truth 0 HU)
ym = y; y = fwd(Lw)[0] + ys; lin, _ = wls(z0_, W0 * y * mu_eff ** 2, -torch.log(y) / mu_eff, 60); im["sim_poly"] = poly(lin, 0.0, 3); im["sim_poly_mc"] = poly(im["sim_poly"], ys, 2); y = ym
log("self-test without scatter term", met(im["sim_poly"]), "with", met(im["sim_poly_mc"]))
im["linear"], rr = wls(z0_, W0 * y * mu_eff ** 2, lm / mu_eff, 80); log("linear", met(im["linear"]), "cg residual", rr)
im["poly"] = poly(im["linear"], 0.0, 3); im["poly_mc"] = poly(im["poly"], ys, 2); im["poly_mc_c"] = poly(im["poly_mc"], ys + a.const, 3); out["constant"] = a.const
for n, sc in (("poly", 0.0), ("poly_mc", ys), ("poly_mc_c", ys + a.const)): out["resid"][n] = resid(im[n], sc); log("fit residual (measured - model) per water-path bin", lb, n, np.round(out["resid"][n], 3).tolist())
for n, x in im.items(): out["metrics"][n] = met(x); log(n, out["metrics"][n])
torch.save(dict(im={n: x.cpu() for n, x in im.items()}, inn=inn.cpu(), cen=cen.cpu(), edge=edge.cpu(), c=c, vox=vox, out=out), os.path.join(a.dir, "jug_recon.pt")); json.dump(out, open(os.path.join(a.dir, "jug_recon.json"), "w"), indent=1); log("ALLDONE")
