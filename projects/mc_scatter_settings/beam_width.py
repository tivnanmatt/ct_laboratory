"""Object scatter against the axial width of the beam, the axial source-detector offset and the filter (one patient, one rotation).
    python beam_width.py --prep prep.pt --out OUT      -> OUT/beam_width.json"""
import argparse, json, os, time
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument("--prep", default="prep.pt"); p.add_argument("--out", default="out"); p.add_argument("--n_source", type=int, default=200); p.add_argument("--hist", type=float, default=1e9); p.add_argument("--runs", type=int, default=2); p.add_argument("--case", type=int, default=0)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; E = np.arange(0.5, 150, 1.0)
from ct_laboratory.pipeline.static_ring import RING
from ct_laboratory.tomography.staticct_projector_3d import build_uniform_static_3d_geometry
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D, views_from_module_orientations
from ct_laboratory.physics.xray.materials import PECSBasis
from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, MCGPU, MonteCarloScatterModel
from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem
d = torch.load(a.prep, weights_only=False); hu = d["hu"].to(dev); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]; tissue = TissueModel(E); k, rho = tissue.classify(hu, lab, d["names"]); M = torch.diag(torch.tensor([v, v, v]))
Et = torch.as_tensor(E, dtype=torch.float32, device=dev); basis = PECSBasis(E).to(dev); R = RING; out = []
def case(name, offset, al, zh):
    S, C, Rm, mask = build_uniform_static_3d_geometry(n_source=a.n_source, source_radius=R["source_radius"], source_z_offset=0.0, n_module=R["n_module"], module_radius=R["module_radius"], module_z_offset=offset, modules_per_source=R["modules_per_source"], device=torch.device("cpu"))
    views, pairs = views_from_module_orientations(S, C, Rm, R["pitch_u"], R["pitch_v"], R["n_u"], R["n_v"], source_module_mask=mask, device=dev)
    b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -(nz - 1) / 2 * v + offset * 0.5])                                   # patient centred on the beam at the axis
    src = SpekpyXraySource(kvp=120.0, dk=1.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, al).to(dev); mc = MonteCarloScatterModel(views, pairs, R["n_u"], R["n_v"], R["pitch_u"], R["pitch_v"], E, histories=a.hist, mcgpu=MCGPU(work=os.path.join(a.out, "mc")), z_half_mm=zh)
    basis = PECSBasis(E).to(dev); spec = flt(src(torch.ones(1, 1, len(E), device=dev)))[0, 0].cpu().double().numpy(); print(name, "spectrum: nan", int(np.isnan(spec).sum()), "inf", int(np.isinf(spec).sum()), "zero", int((spec == 0).sum()), "min positive", float(spec[spec > 0].min()) if (spec > 0).any() else None, flush=True); spec = np.nan_to_num(spec, posinf=0.0); spec = np.maximum(spec, 1e-12 * spec.max()); coef, _ = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=spec)          # before XraySystem, as in pilot.py
    sysm = XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, 0.5).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=mc, target_counts=2.3e6).to(dev); mc.set_object(k, rho, M, b)
    P = VoxelProjector3D(nx, ny, nz, M, b, views, device=dev, backend="cuda", cache="none")
    xb = torch.stack([P.forward_project(im.contiguous()).reshape(-1) for im in tissue.basis_images(k, rho, coef)], 1); shp = (views.shape[0], R["n_u"], R["n_v"])
    with torch.no_grad():
        qp = sysm.object_attenuator(sysm.filter_op(sysm.emission_op(torch.ones(xb.shape[0], 1, len(E), device=dev))), xb)[:, 0]; resp = sysm.detector_op(sysm.interaction_op(torch.eye(len(E), device=dev)[:, None, :])).reshape(-1)
        prim = qp.sum(-1).reshape(shp); py = (qp @ resp).reshape(shp); body = xb.sum(1).reshape(shp) > 0; n_air = float(mc.air_spectrum(dev)[0].sum()); K = 0; t = time.time(); del qp; torch.cuda.empty_cache()
        for r in range(a.runs): mc.seed, mc.calls, mc._simkey = 1 + r, 0, None; Kr, H = mc._simulate(rho); K = K + Kr / a.runs; det = int(mc.last["detected"]); mc.last["rec"] = None; mc._raw = None; torch.cuda.empty_cache()
        est = mc.estimator; sc = est.field(K, (3.6 / 360 * a.n_source, 12.0, 4.0)) * (mc.emitted_photons(dev) * n_air)[:, None, None]; spr = (sc / prim)[body]
        ys = ((est(K, H) * mc.emitted_photons(dev)[:, None, None, None]) @ resp) * n_air; dl = (torch.log(py + ys) - torch.log(py))[body]                 # what scatter removes from the line integral
    fb = {}
    if offset == 0.0:
        from ct_laboratory.pipeline.generative import RampFBP
        R_ = RampFBP(n_source=a.n_source); R_.prepare(1, dev); im = lambda y: R_.sample((-torch.log(y)).reshape(1, -1))[:, :, 0]; x0 = im(py); x1 = im(py + ys); bd = x0 > -500; soft = (x0 > -100) & (x0 < 150); e = x1 - x0
        fb = dict(fbp_shift_body_mean_hu=float(e[bd].mean()), fbp_shift_body_rms_hu=float(e[bd].pow(2).mean().sqrt()), fbp_shift_soft_mean_hu=float(e[soft].mean()), fbp_shift_soft_p5_hu=float(e[soft].quantile(0.05))); torch.save(dict(primary=x0.cpu(), with_scatter=x1.cpu()), os.path.join(a.out, f"fbp_{a.case}.pt")); R_.release()
    r = dict(name=name, offset_mm=offset, al_mm=al, z_half_mm=zh, **fb, seconds=time.time() - t, detected=det, omega_sr=float(np.mean(mc.last["omega"])), mean_energy_keV=float((spec * E).sum() / spec.sum()), scatter_photons_per_ray=float(sc.mean()), primary_median_body=float(prim[body].median()),
             spr_median=float(spr.median()), spr_p95=float(spr.quantile(0.95)), spr_total=float(sc.sum() / prim.sum()), line_integral_shift_mean=float(dl.mean()), line_integral_shift_p95=float(dl.quantile(0.95)))
    out.append(r); print({q: (round(x, 4) if isinstance(x, float) else x) for q, x in r.items()}, flush=True); del P, mc, sysm; torch.cuda.empty_cache()
CASES = [("pilot design", 0.0, 2.5, 16.0), ("5 mm Al", 0.0, 5.0, 16.0), ("5 mm Al, 40 mm offset", 40.0, 5.0, 16.0)] + [(f"5 mm Al, 40 mm offset, beam half-width {zh:.0f} mm", 40.0, 5.0, zh) for zh in (36.0, 72.0, 144.0)]
CASES += [("A: collimated, detector + 8 mm each side", 0.0, 5.0, (-24.0, 24.0)), ("B: shielding-limited, one-sided (-184, +50)", 0.0, 5.0, (-184.0, 50.0)), ("detector rows only", 0.0, 5.0, (-16.0, 16.0))]
case(*CASES[a.case])                                                                  # one case per process: a second x-ray source model in the same process returns an empty spectrum
with open(os.path.join(a.out, f"case_{a.case}.json"), "w") as f: json.dump(out[0], f, indent=1)
print("done")
