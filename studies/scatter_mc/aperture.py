"""Axial detector length 1x / 2x / 4x (32, 64, 128 rows of 1 mm): scatter on the lit modules, and where every emitted photon ends up.

The beam is collimated to the detector rows in each case (a longer detector also irradiates a longer slab).  Same patient, ring, spectrum and
photons per ray in air as demo.py.  Needs an MC-GPU build that prints the end-of-history counters ("FATE" line).

  python aperture.py --prep <prep.pt of demo.py> --out <dir>
"""
import argparse, json, math, os, time
import numpy as np, torch
from ct_laboratory.pipeline.static_ring import RING, ring_views
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
from ct_laboratory.physics.xray.materials.mu_utils import get_mu
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, TISSUES, MCGPU, MonteCarloScatterModel

p = argparse.ArgumentParser(); p.add_argument("--prep", required=True); p.add_argument("--out", required=True); p.add_argument("--n_source", type=int, default=50)
p.add_argument("--hist", type=float, default=4e9, help="histories at 1x; scaled with the beam length"); p.add_argument("--per_run", type=float, default=4e8); p.add_argument("--rows", default="32,64,128")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; t00 = time.time()
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
import spekpy
E = np.arange(1.0, 121.0, 2.0); sp = spekpy.Spek(kvp=120.0, dk=0.5); sp.filter("Al", 2.5); kk, ff = sp.get_spectrum(); q = np.histogram(kk, bins=np.arange(0.0, 122.0, 2.0), weights=ff)[0]; q[E < 6] = 0; q = q / q.sum()
d = torch.load(a.prep, weights_only=False); hu = d["hu"].to(dev); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]
k, rho = TissueModel(E).classify(hu, lab, d["names"]); names = list(TISSUES); M = torch.diag(torch.tensor([v, v, v])); b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -(nz - 1) / 2 * v])
present = [c for c in range(len(names)) if names[c] != "air" and int((k == c).sum()) > 0]; mu = torch.as_tensor(np.stack([get_mu(TISSUES[names[c]][1], E * 1e3, 1.0) for c in present]), dtype=torch.float32, device=dev)
qt = torch.as_tensor(q, dtype=torch.float32, device=dev); log("volume", tuple(hu.shape), "length", nz * v, "mm")
res = {}; keep = {}
FATE = ["unscattered, detected", "unscattered, missed", "absorbed, never scattered", "absorbed after scatter", "scattered, detected, forward", "scattered, detected, backward", "scattered, missed, forward", "scattered, missed, backward", "scattered at least once", "emitted"]
for nv in [int(x) for x in a.rows.split(",")]:
    ring = dict(RING, n_v=nv); views, pairs = ring_views(a.n_source, ring, dev); shp = (len(views), RING["n_u"], nv)
    P = VoxelProjector3D(nx, ny, nz, M, b, views, device=dev, backend="cuda", cache="none"); L = torch.stack([P.forward_project((rho * (k == c)).contiguous()).reshape(-1) for c in present]); T = torch.zeros(L.shape[1], device=dev)
    for c in range(0, L.shape[1], 1 << 20): T[c:c + (1 << 20)] = (qt * torch.exp(-(L[:, c:c + (1 << 20), None] * mu[:, None, :]).sum(0))).sum(1)
    T = T.reshape(shp); Lm = L.sum(0).reshape(shp); del P, L
    mc = MonteCarloScatterModel(views, pairs, RING["n_u"], nv, RING["pitch_u"], RING["pitch_v"], E, mcgpu=MCGPU(work=os.path.join(a.out, "mc"))).to(dev); est = mc.estimator
    nrun = max(1, int(round(a.hist * nv / 32 / a.per_run))); acc, hps, fate, t0 = {}, 0.0, np.zeros(10), time.time(); lit_n = unlit_n = 0.0; ang = {"R": [], "C": []}; nb = 90; em_h = torch.zeros(nb, device=dev)
    for r in range(nrun):
        R = mc.mc.run(k, rho, M, b, views, pairs, E, q, histories=a.per_run, seed=3001 + r, tag="ap", keep_tally=False, hist_max=int(2.4e7)); rec = R["rec"]; mc.last = R; hps += R["histories_per_source"]; w = R["weight"]
        fate += np.array([float(x) for x in [l for l in open(os.path.join(a.out, "mc", "ap", "log.txt")) if "FATE" in l][-1].split()[1:]])
        lit = rec["view"] >= 0; lit_n += w * float(lit.sum()); unlit_n += w * float((~lit).sum())
        for name, m in (("1", rec["nsc"] == 1), ("2", rec["nsc"] == 2), ("3", rec["nsc"] == 3), ("4+", rec["nsc"] >= 4)): K, _ = mc.histograms(rec, m); acc[name] = acc.get(name, 0) + K * w
        # fan angle at which the detected (lit) scattered photons left the source
        S = R["S"][rec["src"]][lit]; d0 = rec["vert"][lit][:, 0] - S; fan = torch.angle(torch.complex(d0[:, 0], d0[:, 1]) * torch.conj(torch.complex(-S[:, 0], -S[:, 1]))) * 180 / math.pi; em_h += w * torch.histc(fan, nb, -45, 45)
        if r == 0:
            m = lit & (rec["nsc"] == 1); d0 = rec["vert"][m][:, 0] - R["S"][rec["src"][m]]; d1 = rec["hit"][m] - rec["vert"][m][:, 0]; th = torch.rad2deg(torch.acos((torch.nn.functional.normalize(d0, dim=1) * torch.nn.functional.normalize(d1, dim=1)).sum(1).clamp(-1, 1))); ray = (rec["ray"][m] & 1) > 0
            ang = dict(Rayleigh_median=float(th[ray].median()), Compton_median=float(th[~ray].median()), all_median=float(th.median()))
        del R, rec; torch.cuda.empty_cache()
    em = mc.emitted_photons(dev)[:, None, None] / hps; f = {n: est.field(K, (est.sigma_source * 0.5, 12.0, 4.0)) * em for n, K in acc.items()}; tot = sum(f.values()); cen = slice(nv // 2 - 16, nv // 2 + 16)
    body = Lm > 50; spr = tot / T; o = dict(rows=nv, histories=float(fate[9]), fate={n: float(x / fate[9]) for n, x in zip(FATE, fate)}, lit_fraction_of_emitted=lit_n / fate[9], unlit_fraction_of_emitted=unlit_n / fate[9], angles=ang, emitted_solid_angle=float(np.mean(mc.last["omega"])))
    o["share"] = {n: float(x.sum() / tot.sum()) for n, x in f.items()}; o["spr_total"] = float(tot.sum() / T.sum()); o["scatter_mean"] = float(tot.mean()); o["scatter_mean_body"] = float(tot[body].mean())
    o["spr_body_median"] = float(spr[body].median()); o["spr_body_p95"] = float(torch.quantile(spr[body][::7][:10000000].float(), 0.95)) if body.sum() < 1.1e8 else None; bc = body[..., cen]
    o["central32"] = dict(scatter_mean_body=float(tot[..., cen][bc].mean()), spr_body_median=float(spr[..., cen][bc].median()), spr_body_mean=float(spr[..., cen][bc].mean()), spr_total=float(tot[..., cen].sum() / T[..., cen].sum()), by_order={n: float(x[..., cen][bc].mean()) for n, x in f.items()})
    # primary transmission and tissue path vs fan angle (central rows), all sources
    vw = views; iu = (torch.arange(32, device=dev) - 15.5); D = vw[:, None, 3:5] + iu[None, :, None] * vw[:, None, 15:16] * vw[:, None, 6:8] - vw[:, None, 0:2]; S = vw[:, None, 0:2].expand_as(D)
    fan = torch.angle(torch.complex(D[..., 0], D[..., 1]) * torch.conj(torch.complex(-S[..., 0], -S[..., 1]))) * 180 / math.pi; ib = ((fan + 45) / (90 / nb)).long().clamp(0, nb - 1).reshape(-1); cnt = torch.bincount(ib, minlength=nb).clamp_min(1)
    o["fan_deg"] = [(-45 + (i + 0.5) * 90 / nb) for i in range(nb)]; o["fan_T"] = (torch.bincount(ib, T[..., cen].mean(-1).reshape(-1), minlength=nb) / cnt).tolist(); o["fan_detected_scatter"] = (em_h / fate[9]).tolist(); o["fan_path"] = (torch.bincount(ib, Lm[..., cen].mean(-1).reshape(-1), minlength=nb) / cnt).tolist()
    o["body_fraction"] = float(body.float().mean()); o["any_fraction"] = float((Lm > 1).float().mean())
    res[str(nv)] = o; s0 = est.src == 0; keep[nv] = dict(tot=est.to_arc(tot)[0].cpu(), T=est.to_arc(T)[0].cpu(), **{"o" + n: est.to_arc(x)[0].cpu() for n, x in f.items()}, spr_row=torch.stack([spr[..., j][body[..., j]].median() for j in range(nv)]).cpu())
    log(nv, "rows,", nrun, "runs,", f"{time.time() - t0:.0f} s", json.dumps({kx: vx for kx, vx in o.items() if not kx.startswith("fan")}, indent=1)); json.dump(res, open(os.path.join(a.out, "aperture.json"), "w"), indent=1); torch.save(keep, os.path.join(a.out, "aperture.pt"))
log("ALLDONE")
