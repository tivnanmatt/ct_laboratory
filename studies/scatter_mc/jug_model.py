"""Water jug 10-29 (120 kV, 25 mA, helical): measured post-log line integrals vs the ct_laboratory forward model, ray by ray.

Object: the pipeline's final reconstruction (spectral-corrected, mu in 1/mm, water reference MU_REF) -> HU -> material class + density
(TissueModel; soft tissue replaced by water).  Primary: exact per-class polyenergetic attenuation, l = -log sum_E w(E) exp(-sum_c mu_c(E) L_c)
with L_c the projected mass path of class c (no basis fit).  Scatter: MC-GPU on the same object and the real (calibrated) ring geometry.

Spectrum / detector variants:
  N  nominal (our study defaults): SpekPy 120 kVp, 2.5 mm Al, 0.5 mm GOS
  P  the pipeline's fitted spectrum for this scan (spectral_fit-96fc50efb5eb, model B): SpekPy 130.06 kVp, 14.91 mm Al, 29 um W, 0.6 mm CsI
Each without scatter and with the MC scatter.  The pipeline's own empirical additive terms (off-focal 7.2 %, room 1.7 %, constant object 0.8 %)
are NOT in these models: what they explain shows up in the residual.

  python jug_model.py --data <jug_data.pt> --out <dir>
"""
import argparse, json, math, os, time
import numpy as np, torch
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D, make_views
from ct_laboratory.physics.xray.materials.mu_utils import get_mu
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, TISSUES, MCGPU, MonteCarloScatterModel

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--out", required=True); p.add_argument("--mc_hist", type=float, default=2e9)
p.add_argument("--n_slot", type=int, default=33); p.add_argument("--rots", default=""); p.add_argument("--save_rot", type=int, default=46)
p.add_argument("--variants", default="N,P"); p.add_argument("--save_scatter", action="store_true", help="keep the scatter signal of every rotation (for jug_recon.py)")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; t00 = time.time()
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
E = np.arange(1.0, 131.0, 2.0); edges = np.arange(0.0, 132.0, 2.0); NAMES = list(TISSUES); WI = NAMES.index("water")
MU_REF = 0.020114105194807053                                                       # water reference of the pipeline's spectral-corrected volume (1/mm)
GOS = {"Gd": 0.8302, "O": 0.0845, "S": 0.0853}; CSI = {"Cs": 0.5115, "I": 0.4885}
VARIANTS = {"N": dict(kvp=120.0, al=2.5, w=0.0, det=GOS, rho_det=7.32, t_det=0.5, label="nominal: 120 kVp, 2.5 mm Al, 0.5 mm GOS"),
            "P": dict(kvp=130.06, al=14.91, w=0.029, det=CSI, rho_det=4.51, t_det=0.6, label="pipeline fit: 130 kVp, 14.9 mm Al, 29 um W, 0.6 mm CsI")}


VARIANTS = {n: VARIANTS[n] for n in a.variants.split(",")}; allys = {}


def spectrum(v):
    import spekpy
    s = spekpy.Spek(kvp=v["kvp"], dk=0.5); s.filter("Al", v["al"])
    if v["w"] > 0: s.filter("W", v["w"])
    k, f = s.get_spectrum(); q = np.histogram(k, bins=edges, weights=f)[0]; q = q / q.sum()                                   # photon fraction per 2 keV bin
    D = E * (1 - np.exp(-get_mu(v["det"], E * 1e3, v["rho_det"]) * v["t_det"]))                                               # energy-integrating detector
    return q, D


d = torch.load(a.data, weights_only=False); lv = d["level"]["box"]; vox, nx, z0, dzs, nz = lv["vox"], lv["nx"], lv["z0"], lv["dz"], lv["nz"]
rots = [int(r) for r in a.rots.split(",")] if a.rots else list(d["rots"]); n_u, n_v = d["n_u"], d["n_v"]
mu = d["vol"].float().to(dev); hu = 1000 * (mu / MU_REF - 1); tissue = TissueModel(E); k, rho = tissue.classify(hu)
# idealised object: the jug is water (1.0 g/cm3) inside its outline (the reconstruction's water is not uniform: -90..+500 HU); outside it the
# reconstruction's own values (table, couch) with the HU classes; streak noise below -850 HU and a 2-voxel ring around the jug -> air
from scipy import ndimage
jug = ndimage.binary_opening((mu > 0.6 * MU_REF).cpu().numpy(), iterations=2)
jug = np.stack([ndimage.binary_fill_holes(jug[:, :, z]) for z in range(jug.shape[2])], 2); lab, nl = ndimage.label(jug); sizes = ndimage.sum(jug, lab, range(1, nl + 1)); jug = lab == (1 + int(np.argmax(sizes)))
ring = ndimage.binary_dilation(jug, iterations=2) & ~jug; jug_t = torch.as_tensor(jug, device=dev); ring_t = torch.as_tensor(ring, device=dev)
air = (hu < -850) | ring_t; k[air] = NAMES.index("air"); rho[air] = 0.0012; k[jug_t] = WI; rho[jug_t] = 1.0
present = [c for c in range(len(NAMES)) if int((k == c).sum()) > 0 and NAMES[c] != "air"]
log("classes", {NAMES[c]: int((k == c).sum()) for c in range(len(NAMES))}, "| water mean density", float(rho[k == WI].mean()))
M = torch.diag(torch.tensor([vox, vox, dzs])); x0 = -(nx // 2) * vox
spec = {n: spectrum(v) for n, v in VARIANTS.items()}
for n, (q, D) in spec.items(): log(n, VARIANTS[n]["label"], "| mean energy of detected signal", float((q * D * E).sum() / (q * D).sum()), "keV | photons > 120 keV", float(q[E > 120].sum()))
mu_c = torch.as_tensor(np.stack([get_mu(TISSUES[NAMES[c]][1], E * 1e3, 1.0) for c in present]), dtype=torch.float32, device=dev)   # [class, E] per g/cm3

# --- MC pair table: every source with the n_slot modules nearest the point opposite it (uniform layout the estimator needs)
S0, C0, U0, V0 = d["S"], d["C"], d["U"], d["V"]; vs, vm = d["view_source"].numpy(), d["view_module"].numpy()
sid = np.unique(vs); mid = np.unique(vm); si = {s: i for i, s in enumerate(sid)}; mi = {m: i for i, m in enumerate(mid)}
Ss = torch.stack([S0[np.nonzero(vs == s)[0][0]] for s in sid]); Cm = torch.stack([C0[vm == m].mean(0) for m in mid]); Um = torch.stack([U0[np.nonzero(vm == m)[0][0]] for m in mid]); Vm = torch.stack([V0[np.nonzero(vm == m)[0][0]] for m in mid])
axis = Cm[:, :2].mean(0); a_s = torch.atan2(Ss[:, 1] - axis[1], Ss[:, 0] - axis[0]); a_c = torch.atan2(Cm[:, 1] - axis[1], Cm[:, 0] - axis[0])
rel = torch.angle(torch.exp(1j * (a_c[None] - a_s[:, None] - math.pi)).to(torch.complex64)).abs()                                     # [source, module]
lit = torch.zeros(len(sid), len(mid), dtype=torch.bool); lit[[si[s] for s in vs], [mi[m] for m in vm]] = True
sel = torch.argsort(rel, dim=1)[:, : a.n_slot]                                                              # nearest-opposite modules
pairs = torch.stack([torch.arange(len(sid))[:, None].expand(-1, a.n_slot).reshape(-1), sel.reshape(-1)], 1)
pidx = -torch.ones(len(sid), len(mid), dtype=torch.long); pidx[pairs[:, 0], pairs[:, 1]] = torch.arange(len(pairs))
mcv_of_view = pidx[[si[s] for s in vs], [mi[m] for m in vm]]; log("MC pairs", len(pairs), "| measured views not in the MC table", int((mcv_of_view < 0).sum()), "of", len(vs))
# MC-GPU needs outward panel normals (u x v); the calibrated rows run along -z (normal inward) -> flip v for the MC and flip its images back
flipv = bool((torch.linalg.cross(Um, Vm)[:, :2] * (Cm[:, :2] - Cm[:, :2].mean(0))).sum(1).mean() < 0); log("panel rows run along -z: flip v for MC-GPU" if flipv else "panel normals outward")
mc_views, _ = make_views(Ss, Cm, Um, -Vm if flipv else Vm, d["pitch_u"], d["pitch_v"], n_u, n_v, pairs=pairs, device=dev)
views0, _ = make_views(S0, C0, U0, V0, d["pitch_u"], d["pitch_v"], n_u, n_v, pairs=torch.stack([torch.arange(len(vs))] * 2, 1), device=dev)

# MC-GPU transports inside the voxel box and only detects outside it: crop the phantom to a square that fits inside the detector ring
ax_ = Cm[:, :2].mean(0).numpy(); Rd = float(np.linalg.norm(Cm[:, :2].numpy() - ax_, axis=1).min()); half = 0.95 * Rd / math.sqrt(2)
i0 = [max(0, int(round((ax_[j] - half - x0) / vox))) for j in (0, 1)]; nn = int(2 * half / vox); i1 = [min(nx, i0[j] + nn) for j in (0, 1)]
k_mc = k[i0[0]:i1[0], i0[1]:i1[1]].contiguous(); rho_mc = rho[i0[0]:i1[0], i0[1]:i1[1]].contiguous(); b_crop = torch.tensor([i0[0] * vox, i0[1] * vox, 0.0])
lost = float(rho[(k != NAMES.index("air"))].sum() - rho_mc[(k_mc != NAMES.index("air"))].sum()) / float(rho[(k != NAMES.index("air"))].sum())
log(f"MC phantom cropped to {k_mc.shape} around the ring axis {ax_.round(1)} (half width {half:.0f} mm, ring radius {Rd:.0f} mm): mass outside the crop {100 * lost:.2f} %")
res = dict(variants={n: v["label"] for n, v in VARIANTS.items()}, rots=rots, bins={}, air={}, classes=[NAMES[c] for c in present]); keep = {}
lb = np.arange(0, 330, 5.0)
for ri, r in enumerate(rots):
    off = r * d["dz_rot"]; b = torch.tensor([x0, x0, z0 - off])                                                                       # rotation r = object shifted by -r * pitch in the rotation-0 frame
    P = VoxelProjector3D(nx, nx, nz, M, b, views0, device=dev, backend="cuda", cache="column")
    L = torch.stack([P.forward_project((rho * (k == c)).contiguous()).reshape(-1) for c in present])                                   # [class, ray] g/cm3 * mm
    lm = d["l"][d["rots"].index(r)].to(dev); wv = d["w"][d["rots"].index(r)].to(dev); Lw = L[present.index(WI)]; Lo = L.sum(0) - Lw
    model = {}
    for n, (q, D) in spec.items():
        wE = torch.as_tensor(q * D / (q * D).sum(), dtype=torch.float32, device=dev); T = torch.zeros_like(lm)
        for c0 in range(0, len(lm), 1 << 21): T[c0:c0 + (1 << 21)] = (wE[None] * torch.exp(-(L[:, c0:c0 + (1 << 21), None] * mu_c[:, None, :]).sum(0))).sum(1)
        # MC scatter: object shifted, views of rotation 0
        mcs = MonteCarloScatterModel(mc_views, pairs, n_u, n_v, d["pitch_u"], d["pitch_v"], E, histories=1e9, mcgpu=MCGPU(work=os.path.join(a.out, "mc"))).to(dev)
        qmc = np.where(E <= 119.0, q, 0.0); mcs.air_spectrum = lambda device, qmc=qmc: torch.as_tensor(qmc, dtype=torch.float32, device=device)[None]
        mcs.set_object(k_mc, rho_mc, M.to(dev), (b + b_crop).to(dev)); nrun = max(1, int(round(a.mc_hist / 1e9))); Ks = Hs = None; tm = time.time()
        for j in range(nrun):
            mcs.histories, mcs.seed, mcs.calls, mcs._simkey = a.mc_hist / nrun, 7 + 100 * ri + j, 0, None; K, H = mcs._simulate(rho_mc)
            if j == 0:
                rec = mcs.last["rec"]; half = torch.arange(len(rec["view"]), device=dev) % 2 == 0; KA, _ = mcs.histograms(rec, half); KB, _ = mcs.histograms(rec, ~half)
                cv = mcs.estimator.select(KA, KB, set_best=False); mcs.estimator.sigma_source, mcs.estimator.sigma_u, mcs.estimator.sigma_v = cv[0][:3]
            Ks = K.clone() if Ks is None else Ks + K; Hs = H.clone() if Hs is None else Hs + H
        L_ = mcs.last; em = mcs.emitted_photons(dev)
        log(f"  MC: detected {L_['detected']}, on lit pixels {int((L_['rec']['view'] >= 0).sum())}, weight {L_['weight']}, histories/source {L_['histories_per_source']:.3g}, omega {np.mean(L_['omega']):.3g} sr, "
            f"emitted/ray-in-air mean {float(em.mean()):.3g}, K sum {float(Ks.sum()):.3g}, H sum {float(Hs.sum()):.3g}")
        pr = mcs.estimator(Ks / nrun, Hs / nrun) * em[:, None, None, None]                                       # scatter photons per ray-in-air photon [mc view, u, v, E]
        Dn = torch.as_tensor(D / (q * D).sum() * qmc.sum(), dtype=torch.float32, device=dev)                                            # signal per photon (air = 1); MC carries the photons <= 120 keV only
        ys_mc = (pr * Dn).sum(-1); ys_mc = (ys_mc.flip(-1) if flipv else ys_mc).reshape(len(pairs), -1)                                                                               # [mc view, pixel]
        mv = mcv_of_view.to(dev); ys = torch.where(mv[:, None] >= 0, ys_mc[mv.clamp_min(0)], torch.zeros(1, device=dev)).reshape(-1)
        model[n] = -torch.log(T.clamp_min(1e-9)); model[n + "+S"] = -torch.log((T + ys).clamp_min(1e-9))
        log(f"rot {r} {n}: scatter signal (air = 1): mean over object rays {float(ys[(Lw > 50) & wv].mean()):.4f}, max {float(ys.max()):.4f} | MC {nrun} x {a.mc_hist / nrun:.0e} in {time.time() - tm:.0f} s, bandwidths {cv[0][:3]}, scatter/primary in the object (median) {float((ys / T)[(Lw > 50) & wv].median()):.3f}")
        if a.save_scatter: allys[(r, n)] = ys.cpu()
        if r == a.save_rot: keep["ys_" + n] = ys.cpu(); keep["T_" + n] = T.cpu()
    obj = wv & (L.sum(0) > 1.0); air = wv & (L.sum(0) < 0.05)
    for n, lmod in model.items():
        rr = (lm - lmod); res["air"].setdefault(n, []).append(dict(rot=r, mean=float(rr[air].mean()), median=float(rr[air].median()), n=int(air.sum())))
        idx = torch.bucketize(Lw[obj], torch.as_tensor(lb, device=dev, dtype=torch.float32)); rv = rr[obj]; ct = torch.bincount(idx, minlength=len(lb) + 1).float()
        mean = torch.bincount(idx, rv, minlength=len(lb) + 1) / ct.clamp_min(1); sd = (torch.bincount(idx, rv ** 2, minlength=len(lb) + 1) / ct.clamp_min(1) - mean ** 2).clamp_min(0).sqrt()
        res["bins"].setdefault(n, []).append(dict(rot=r, mean=mean.tolist(), sd=sd.tolist(), count=ct.tolist()))
        log(f"rot {r} {n:4s}: residual (measured - model) in the object: mean {float(rv.mean()):+.4f}, rms {float(rv.pow(2).mean().sqrt()):.4f}; air rays {res['air'][n][-1]['mean']:+.4f}")
    if r == a.save_rot: keep.update(lm=lm.cpu(), w=wv.cpu(), Lw=Lw.cpu(), Lo=Lo.cpu(), **{"l_" + n: v.cpu() for n, v in model.items()})
    del P, L; torch.cuda.empty_cache()
res["lbins"] = lb.tolist(); json.dump(res, open(os.path.join(a.out, "jug_model.json"), "w"), indent=1)
torch.save(dict(keep=keep, view_module=d["view_module"], view_source=d["view_source"], n_u=n_u, n_v=n_v, save_rot=a.save_rot, res=res, ys=allys, jug=torch.as_tensor(jug)), os.path.join(a.out, "jug_model.pt")); log("done")
