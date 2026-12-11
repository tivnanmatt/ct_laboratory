"""Full patient, every rotation: hybrid simulation (polyenergetic primary + low-count Monte Carlo scatter, smoothed) against a higher-count
reference, and ramp FBP of both.  Ring with an axial source-detector offset and a beam window along z.
    python patient.py --prep prep.pt --out OUT [--low 1e8 --high 1e9 --offset 40 --al_mm 5 --window -24,24]"""
import argparse, json, math, os, time
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument("--prep", default="prep.pt"); p.add_argument("--out", default="out"); p.add_argument("--n_source", type=int, default=200); p.add_argument("--low", type=float, default=1e8); p.add_argument("--high", type=float, default=1e9)
p.add_argument("--high_runs", type=int, default=1); p.add_argument("--offset", type=float, default=40.0); p.add_argument("--al_mm", type=float, default=5.0); p.add_argument("--kvp", type=float, default=120.0); p.add_argument("--window", default="-24,24", help="beam along z at the far wall, mm from the detector mid-plane")
p.add_argument("--win_slices", type=int, default=28); p.add_argument("--rot", default="", help="first,last rotation (default all)"); p.add_argument("--stage", default="sim,fbp")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; E = np.arange(0.5, 150, 1.0); t00 = time.time(); win = tuple(float(x) for x in a.window.split(","))
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
from ct_laboratory.pipeline.static_ring import RING, SCAN, ring_views, rotation_plan
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
ring = dict(RING, module_z_offset=a.offset, z_center=a.offset * RING["source_radius"] / (RING["source_radius"] + RING["module_radius"])); scan = dict(SCAN, win_slices=a.win_slices); dz = scan["dz"]
d = torch.load(a.prep, weights_only=False); hu = d["hu"].to(dev).float(); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]; n_z = int(round(nz * v / dz)); z0, step, n_rot = rotation_plan(n_z, scan)
bz_win = -(scan["win_slices"] - 1) / 2 * dz + ring["z_center"]
def b_of(i): return torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, bz_win + (-z0 - i * step) * dz - dz / 2 + v / 2])      # tissue grid in ring coordinates at rotation i (same patient position as the step-and-shoot operator)
r0, r1 = (0, n_rot - 1) if not a.rot else tuple(int(x) for x in a.rot.split(",")); rots = list(range(r0, r1 + 1)); log(f"{n_rot} rotations for {n_z} slices; running {r0}..{r1}; ring", ring, "window", win)

def sim():
    from ct_laboratory.physics.xray.materials import PECSBasis
    from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
    from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
    from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
    from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
    from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, MCGPU, MonteCarloScatterModel
    from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem
    tissue = TissueModel(E); k, rho = tissue.classify(hu, lab, d["names"]); M = torch.diag(torch.tensor([v, v, v])); views, pairs = ring_views(a.n_source, ring, dev); Et = torch.as_tensor(E, dtype=torch.float32, device=dev)
    src = SpekpyXraySource(kvp=a.kvp, dk=1.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, a.al_mm).to(dev); basis = PECSBasis(E).to(dev); spec = flt(src(torch.ones(1, 1, len(E), device=dev)))[0, 0].cpu().double().numpy(); spec = np.maximum(spec, 1e-12 * spec.max())
    coef, _ = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=spec); mc = MonteCarloScatterModel(views, pairs, RING["n_u"], RING["n_v"], RING["pitch_u"], RING["pitch_v"], E, histories=a.low, mcgpu=MCGPU(work=os.path.join(a.out, "mc")), z_half_mm=win)
    sysm = XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, 0.5).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=mc, target_counts=2.3e6).to(dev); est = mc.estimator; ns = a.n_source; shp = (views.shape[0], RING["n_u"], RING["n_v"])
    resp = sysm.detector_op(sysm.interaction_op(torch.eye(len(E), device=dev)[:, None, :])).reshape(-1); n_air = float(mc.air_spectrum(dev)[0].sum()); bimg = [im.contiguous() for im in tissue.basis_images(k, rho, coef)]; rows = []; bw = None
    Y = dict(primary=torch.zeros(n_rot, *shp, dtype=torch.float16), s_low=torch.zeros(n_rot, *shp, dtype=torch.float16), s_high=torch.zeros(n_rot, *shp, dtype=torch.float16))
    def run(h, seed):
        mc.histories, mc.seed, mc.calls, mc._simkey = h, seed, 0, None; K, H = mc._simulate(rho); return K, H
    def signal(K, H, sg): keep = (est.sigma_source, est.sigma_u, est.sigma_v); est.sigma_source, est.sigma_u, est.sigma_v = sg; s = ((est(K, H) * mc.emitted_photons(dev)[:, None, None, None]) @ resp) * n_air; est.sigma_source, est.sigma_u, est.sigma_v = keep; return s
    order = sorted(rots, key=lambda i: abs(i - (r0 + r1) / 2))                                                             # middle rotation first: its held-out bandwidths are used for all
    for i in order:
        t = time.time(); b = b_of(i); mc.set_object(k, rho, M, b); P = VoxelProjector3D(nx, ny, nz, M, b, views, device=dev, backend="cuda", cache="none")
        with torch.no_grad():
            xb = torch.stack([P.forward_project(im).reshape(-1) for im in bimg], 1); qp = sysm.object_attenuator(sysm.filter_op(sysm.emission_op(torch.ones(xb.shape[0], 1, len(E), device=dev))), xb)[:, 0]; py = (qp @ resp).reshape(shp); pn = qp.sum(-1).reshape(shp); body = xb.sum(1).reshape(shp) > 0; del qp, P
            K, H = run(a.low, 1 + i); t_low = float(mc.last["seconds"])
            if bw is None:
                rec = mc.last["rec"]; half = torch.arange(len(rec["view"]), device=dev) % 2 == 0; Ka, _ = mc.histograms(rec, half); Kb, _ = mc.histograms(rec, ~half); bw = est.select(Ka, Kb, set_best=False)[0][:3]; log("held-out bandwidths (sources, arc px, row px)", bw)
            mc.last["rec"] = None; mc._raw = None; torch.cuda.empty_cache(); s_low = signal(K, H, bw); f_low = est.field(K, bw); Kh = 0; Hh = 0; hps = 0.0; t_high = 0.0
            for r in range(a.high_runs): Kr, Hr = run(a.high / a.high_runs, 1001 + 97 * i + r); Kh = Kh + Kr; Hh = Hh + Hr; hps += mc.last["histories_per_source"]; t_high += float(mc.last["seconds"]); mc.last["rec"] = None; mc._raw = None; torch.cuda.empty_cache()
            T = Kh / a.high_runs; Hh = Hh / a.high_runs; s_high = signal(T, Hh, (0.9 / 360 * ns, 12.0, 16.0)); mse = ((f_low - T) ** 2).mean() - T.mean() / hps                       # unbiased against the independent reference, whatever its noise
            wl = ((mc.emitted_photons(dev) * n_air)[:, None, None] / (pn + s_high / resp.mean().clamp_min(1e-12) * 0 + (est.field(T, (0.9 / 360 * ns, 12.0, 16.0)) * (mc.emitted_photons(dev) * n_air)[:, None, None]))) ** 2 * body
            msl = (wl * (f_low - T) ** 2).sum() / body.sum().clamp_min(1) - (wl * T).sum() / body.sum().clamp_min(1) / hps; spr = (s_high / py)[body]
        row = dict(rotation=i, body_fraction=float(body.float().mean()), field_error=float(mse.clamp_min(0).sqrt() / T.mean()), line_integral_error=float(msl.clamp_min(0).sqrt()), spr_median=float(spr.median()) if body.any() else 0.0, spr_p95=float(spr.quantile(0.95)) if body.any() else 0.0,
                   smoothed_low_vs_high_signal=float((s_low - s_high).pow(2).mean().sqrt() / s_high.mean()), seconds_low=t_low, seconds_high=t_high, seconds_total=time.time() - t)
        rows.append(row); Y["primary"][i] = py.cpu().half(); Y["s_low"][i] = s_low.cpu().half(); Y["s_high"][i] = s_high.cpu().half(); log({q: (round(x, 4) if isinstance(x, float) else x) for q, x in row.items()}, f"| {len(rows)}/{len(order)} done")
        with open(os.path.join(a.out, "sim.json"), "w") as f: json.dump(dict(args=vars(a), n_rot=n_rot, bandwidths=[float(x) for x in bw], n_air=n_air, rows=rows), f, indent=1)
    torch.save(Y, os.path.join(a.out, "sim.pt")); log("sim done")

def fbp():
    from ct_laboratory.pipeline.generative import RampFBP
    from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel
    Y = torch.load(os.path.join(a.out, "sim.pt")); R_ = RampFBP(n_source=a.n_source, ring=ring, scan=scan); t = time.time(); R_.prepare(n_z, dev); log("fbp operator ready", time.time() - t)
    ok = torch.zeros(n_rot, dtype=torch.bool); ok[rots] = True
    def im(y): l = -torch.log(y.float().clamp_min(1e-6)).reshape(n_rot, -1).to(dev); l[~ok.to(dev)] = 0; return R_.sample(l).cpu()
    py = Y["primary"].float(); X = dict(primary=im(py), high=im(py + Y["s_high"].float()), low=im(py + Y["s_low"].float())); log("fbp done", time.time() - t)
    truth = torch.nn.functional.interpolate(hu.cpu()[None, None], size=(X["primary"].shape[0], X["primary"].shape[1], n_z), mode="nearest")[0, 0] if False else None
    zs = slice(scan["win_slices"], n_z - scan["win_slices"]) if len(rots) == n_rot else slice(max(0, rots[0] * step), min(n_z, rots[-1] * step + 1)); body = X["primary"][:, :, zs] > -500; e = (X["low"] - X["high"])[:, :, zs]; s = (X["high"] - X["primary"])[:, :, zs]
    out = dict(fbp_low_minus_high=dict(mean_hu=float(e[body].mean()), rms_hu=float(e[body].pow(2).mean().sqrt()), p99_abs_hu=float(e[body].abs().flatten()[::37].quantile(0.99))), scatter_shift_high_minus_primary=dict(mean_hu=float(s[body].mean()), rms_hu=float(s[body].pow(2).mean().sqrt())),
               primary_body_mean_hu=float(X["primary"][:, :, zs][body].mean()), truth_body_mean_hu=float(hu[hu > -500].mean()), slices=[zs.start, zs.stop])
    log(out); torch.save({q: x.half() for q, x in X.items()}, os.path.join(a.out, "fbp.pt"))
    with open(os.path.join(a.out, "fbp.json"), "w") as f: json.dump(out, f, indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    kz = (zs.start + zs.stop) // 2; jy = X["primary"].shape[1] // 2; fig, ax = plt.subplots(2, 4, figsize=(15, 7.6), facecolor="black"); fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.02, hspace=0.14); asp = dz / R_.dx
    cols = [("primary only", X["primary"], (-1350, 150)), ("reference scatter", X["high"], (-1350, 150)), ("hybrid: low-count scatter", X["low"], (-1350, 150)), (f"hybrid minus reference (window +-20 HU)\nrms {out['fbp_low_minus_high']['rms_hu']:.1f} HU in the body", X["low"] - X["high"], (-20, 20))]
    for q, (name, x, w) in zip(ax.T, cols):
        x = x.float(); q[0].imshow(x[:, :, kz].T.numpy(), cmap="gray", vmin=w[0], vmax=w[1]); q[0].set_title(name, color="white", fontsize=9); q[0].axis("off"); q[1].imshow(x[:, jy, :].T.numpy(), cmap="gray", vmin=w[0], vmax=w[1], aspect=asp, origin="lower"); q[1].axis("off")
    fig.text(0.005, 0.96, f"Full patient, {len(rots)} rotations, {a.n_source} sources, ramp FBP.  Hybrid {a.low:.0e} and reference {a.high:.0e} histories per rotation.  Top: axial.  Bottom: coronal.", color="white", fontsize=10, ha="left")
    fig.savefig(os.path.join(a.out, "fig_patient.png"), dpi=140, facecolor="black"); log("figure written")

for st in a.stage.split(","): dict(sim=sim, fbp=fbp)[st]()
