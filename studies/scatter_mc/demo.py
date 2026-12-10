"""Monte Carlo scatter demonstration: polyenergetic static-CT ring model of one CT-RATE patient with MC-GPU object scatter.

  python demo.py prep  --case valid_108_a_1         HU volume at --vox mm, TotalSegmentator labels (if installed), tissue model
  python demo.py sim                                 primary (polyenergetic), scatter models, low-count estimator vs high-count reference
  python demo.py grad                                score-function gradient vs finite differences
Outputs in --out (figures are made by figures.py from the saved tensors).
"""
import argparse, json, math, os, time
import numpy as np, torch, torch.nn.functional as F
from ct_laboratory.pipeline.static_ring import RING, ring_views
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
from ct_laboratory.physics.xray.materials import PECSBasis
from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
from ct_laboratory.physics.xray.scatter import ZeroScatterModel, ConstantScatterModel, ConstantScatterFractionModel
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, TISSUES, MCGPU, MonteCarloScatterModel, ScatterFieldEstimator
from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem

p = argparse.ArgumentParser(); p.add_argument("stage"); p.add_argument("--case", default="valid_108_a_1"); p.add_argument("--out", default="/app/out/scatter_demo"); p.add_argument("--vox", type=float, default=3.0)
p.add_argument("--n_source", type=int, default=50); p.add_argument("--kvp", type=float, default=120.0); p.add_argument("--al_mm", type=float, default=2.5); p.add_argument("--gos_mm", type=float, default=0.5)
p.add_argument("--photons", type=float, default=2.3e6, help="detected photons per ray in air per source (128 mAs per rotation / 200 sources * 3.6e6)")
p.add_argument("--low", type=float, default=2e8); p.add_argument("--high", type=float, default=2e10); p.add_argument("--z_mm", type=float, default=None, help="world z of the detector plane inside the volume (default: centre)")
p.add_argument("--iters", type=int, default=100); p.add_argument("--tomo_hist", type=float, default=5e8); p.add_argument("--lr", type=float, default=0.05); p.add_argument("--block", type=int, default=4); p.add_argument("--panels", default="unlit", help="unlit: modules outside the primary fan (pure scatter, measurable); all: scatter on every module (assumes the primary is separated)"); p.add_argument("--tag", default="tomo")
p.add_argument("--fov", type=float, default=420.0); p.add_argument("--no_seg", action="store_true")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; t00 = time.time()
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
E = np.arange(0.5, 150, 1.0)


def prep():
    from ct_laboratory.pipeline.image_datasets import CTRate
    ds = CTRate(split="valid", fov_mm=a.fov, slice_mm=1.5, keep_downloads=True, inputs_dir="/app/inputs"); d = ds.get(a.case, device=dev); x, sp = d["image"], d["spacing_mm"]
    size = [int(round(x.shape[i] * sp[i] / a.vox)) for i in range(3)]; hu = F.interpolate(x[None, None], size=size, mode="trilinear", align_corners=False)[0, 0].clamp(-1024, 3000)
    lab, names = None, None
    if not a.no_seg:
        try:
            import nibabel as nib
            from totalsegmentator.python_api import totalsegmentator
            from totalsegmentator.map_to_binary import class_map
            src = os.path.join(ds.cache, ds._rel(a.case)); seg_f = os.path.join(a.out, "seg.nii.gz")
            if not os.path.exists(seg_f): totalsegmentator(src, seg_f, ml=True, fast=True, quiet=True)
            names = {int(k): v for k, v in class_map["total"].items()}; t = torch.from_numpy(np.asarray(nib.load(seg_f).dataobj).astype(np.int16)).to(dev); spz = float(nib.load(src).header.get_zooms()[2])
            if t.shape[0] > 600: t = t[::2, ::2]
            nz = x.shape[2]; t = F.interpolate(t[None, None].float(), size=(t.shape[0], t.shape[1], nz), mode="nearest")[0, 0]
            n = x.shape[0]; full = torch.zeros((n, n, nz), device=dev); q = min(n, t.shape[0]); s0 = (t.shape[0] - q) // 2; d0 = (n - q) // 2; r = min(n, t.shape[1]); s1 = (t.shape[1] - r) // 2; d1 = (n - r) // 2
            full[d0:d0 + q, d1:d1 + r] = t[s0:s0 + q, s1:s1 + r]; lab = F.interpolate(full[None, None], size=size, mode="nearest")[0, 0].long(); log("TotalSegmentator labels", int((lab > 0).sum()), "voxels")
        except Exception as e: log("no segmentation:", repr(e)[:200])
    torch.save(dict(hu=hu.cpu(), lab=None if lab is None else lab.cpu().short(), names=names, vox=a.vox, case=a.case), os.path.join(a.out, "prep.pt")); log("prep", tuple(hu.shape), "mean HU", float(hu.mean()))


def setup(histories):
    d = torch.load(os.path.join(a.out, "prep.pt")); hu = d["hu"].to(dev); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]
    tissue = TissueModel(E); k, rho = tissue.classify(hu, lab, d["names"])
    zc = (nz - 1) / 2 * v if a.z_mm is None else a.z_mm; M = torch.diag(torch.tensor([v, v, v])); b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -zc])
    views, pairs = ring_views(a.n_source, RING, dev); P = VoxelProjector3D(nx, ny, nz, M, b, views, device=dev, backend="cuda", cache="none")
    Et = torch.as_tensor(E, dtype=torch.float32, device=dev); src = SpekpyXraySource(kvp=a.kvp, dk=1.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, a.al_mm).to(dev)
    basis = PECSBasis(E).to(dev); spec = flt(src(torch.ones(1, 1, len(E), device=dev)))[0, 0].cpu().numpy()
    coef, res = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=spec); log("PE/CS fit residual per class", dict(zip(TISSUES, np.round(res, 4))))
    xb = torch.stack([P.forward_project(img.contiguous()).reshape(-1) for img in tissue.basis_images(k, rho, coef)], 1)                    # [n_rays, 2] basis line integrals
    mc = MonteCarloScatterModel(views, pairs, RING["n_u"], RING["n_v"], RING["pitch_u"], RING["pitch_v"], E, histories=histories, mcgpu=MCGPU(work=os.path.join(a.out, "mc")))
    def system(scatter_op):
        return XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, a.gos_mm).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=scatter_op, target_counts=a.photons).to(dev)
    return dict(hu=hu, k=k, rho=rho, M=M, b=b, views=views, pairs=pairs, P=P, xb=xb, mc=mc, system=system, tissue=tissue, coef=coef, vox=v, spec=spec)


def sim():
    s = setup(a.low); mc, xb = s["mc"], s["xb"]; nview = s["views"].shape[0]; shp = (nview, RING["n_u"], RING["n_v"]); out = dict(args=vars(a))
    sysm = s["system"](mc); mc.set_object(s["k"], s["rho"], s["M"], s["b"])
    with torch.no_grad():
        q_air = mc.air_spectrum(dev)[0]; qp = sysm.object_attenuator(sysm.filter_op(sysm.emission_op(torch.ones(xb.shape[0], 1, len(E), device=dev))), xb)[:, 0]     # primary [ray, E]
        prim = qp.sum(-1).reshape(shp); log("primary photons per ray: air", float(q_air.sum()), "median", float(prim.median()), "min", float(prim.min()))
        # --- reference (high count) and low count, independent seeds
        res = {}
        for name, h, seed in (("low", a.low, 1), ("ref", a.high, 1001)):
            nrun = max(1, int(round(h / 1e9))) if name == "ref" else 1; acc = None; t0 = time.time(); mcs = 0.0
            for r in range(nrun):
                mc.histories, mc.seed, mc.calls, mc._simkey = h / nrun, seed + r, 0, None; sc = mc(xb)[:, 0]; L = mc.last; mcs += L["seconds"]
                K, H = mc.histograms(L["rec"]); half = torch.arange(len(L["rec"]["view"]), device=dev) % 2 == 0; KA, _ = mc.histograms(L["rec"], half); KB, _ = mc.histograms(L["rec"], ~half)
                cur = dict(K=K * L["weight"], H=H * L["weight"], KA=KA, KB=KB, hps=L["histories_per_source"], detected=L["detected"], tally=L["tally"])
                acc = cur if acc is None else {k: acc[k] + cur[k] for k in cur}
            acc["tally"] = acc["tally"] / nrun; res[name] = dict(sc=sc, last=L, sec=time.time() - t0, mcs=mcs, scale=(mc.emitted_photons(dev) * q_air.sum() / acc["hps"]), **acc)
            log(f"{name}: {h:.1e} histories in {nrun} run(s), {mcs:.1f} s in MC-GPU incl. file I/O, {acc['detected']} scattered photons detected, {int(acc['K'].sum())} on lit pixels = {float(acc['K'].mean()):.3f} per pixel, truncated {L['truncated']:.4f}")
        # --- check of geometry and normalisation: MC primary (image tally, all sources summed) against the deterministic polyenergetic primary
        ref = res["ref"]; G = ref["last"]["G"]; em = mc.emitted_photons(dev) * q_air.sum(); Ek = torch.as_tensor(E, dtype=torch.float32, device=dev) * 1e3
        det = torch.zeros(len(G["C"]), RING["n_u"], RING["n_v"], device=dev); det.index_add_(0, s["pairs"][:, 1], (qp @ Ek).reshape(shp) / em[:, None, None])
        mcp = torch.as_tensor(ref["tally"][:, 0], dtype=torch.float32, device=dev).permute(0, 2, 1); ratio = (mcp.sum() / det.sum()).item(); pix = (mcp / det).flatten()
        out["primary_check"] = dict(ratio_of_sums=ratio, pixel_ratio_median=float(pix.median()), pixel_ratio_p05=float(pix.quantile(0.05)), pixel_ratio_p95=float(pix.quantile(0.95)), corr=float(torch.corrcoef(torch.stack([mcp.flatten(), det.flatten()]))[0, 1]))
        log("MC primary / deterministic primary:", out["primary_check"])
        ref, low = res["ref"], res["low"]; est = mc.estimator
        # reference field: the high-count histogram with a light smoothing only
        ref_field = est.field(ref["K"], (est.sigma_source * 0.25, 4.0, 2.0)) * ref["scale"][:, None, None]; raw_low = low["K"] * low["scale"][:, None, None]
        cv = est.select(low["KA"], low["KB"], set_best=False); log("held-out likelihood, best bandwidths (source, u, v):", cv[:3])
        fields = {"default": est.field(low["K"]) * low["scale"][:, None, None], "cv": est.field(low["K"], cv[0][:3]) * low["scale"][:, None, None]}
        err = lambda f: float((f - ref_field).pow(2).mean().sqrt() / ref_field.mean())
        out["nrmse"] = dict(raw=err(raw_low), **{k: err(v) for k, v in fields.items()}); log("field error vs reference (rms / mean):", out["nrmse"])
        out["cv"] = cv[:10]; out["spr_mean"] = float(ref_field.sum() / prim.sum()); out["spr_median_ray"] = float((ref_field / prim).median()); out["scatter_mean_photons"] = float(ref_field.mean())
        log("scatter photons per ray (mean)", out["scatter_mean_photons"], "scatter / primary: total", out["spr_mean"], "median per ray", out["spr_median_ray"])
        # --- the other scatter models, matched to the reference in the mean
        const = ConstantScatterModel(target_scatter_photons=out["scatter_mean_photons"]).calibrate_scatter(sysm.basis_materials, sysm.emission_op, sysm.filter_op)(xb, qp[:, None])[:, 0]
        frac = ConstantScatterFractionModel(scatter_to_primary=out["spr_mean"]).calibrate_scatter(sysm.basis_materials, sysm.emission_op, sysm.filter_op)(xb, qp[:, None])[:, 0]
        # --- detected signal y (energy integrating, air = 1) and line-integral bias for every model
        def y_of(scatter): return sysm.detector_op(sysm.interaction_op((qp + scatter)[:, None])).reshape(shp)
        est.sigma_source, est.sigma_u, est.sigma_v = cv[0][:3]; mc.histories, mc.seed, mc.calls, mc._simkey = a.low, 1, 0, None; sc_low = mc(xb)[:, 0]
        shape_ref = est.shape(ref["H"]); sc_ref = (ref_field[..., None] * shape_ref[est.slot][:, None, None, :]).reshape(-1, len(E))
        ys = dict(primary=y_of(torch.zeros_like(qp)), mc_ref=y_of(sc_ref), mc_low=y_of(sc_low), constant=y_of(const), fraction=y_of(frac))
        l_true = -torch.log(ys["mc_ref"]); out["line_integral_rmse_vs_reference"] = {k: float((-torch.log(v) - l_true).pow(2).mean().sqrt()) for k, v in ys.items()}
        log("line integral error if the model were used in place of the reference scatter:", out["line_integral_rmse_vs_reference"])
        out["timing"] = dict(low_mc_s=low["mcs"], ref_mc_s=ref["mcs"], low_hist=a.low, ref_hist=a.high, low_log=open(os.path.join(a.out, "mc", os.listdir(os.path.join(a.out, "mc"))[0], "log.txt")).read()[-600:]); out["counts_per_pixel_low"] = float(low["K"].mean())
        rec = low["last"]["rec"]; keep = torch.randperm(len(rec["src"]), device=dev)[:200000]
        torch.save(dict(prim=prim.cpu(), ref_field=ref_field.cpu(), raw_low=raw_low.cpu(), low_default=fields["default"].cpu(), low_cv=fields["cv"].cpu(), const=const.sum(-1).reshape(shp).cpu(), frac=frac.sum(-1).reshape(shp).cpu(),
                        ys={k: v.cpu() for k, v in ys.items()}, shape_ref=shape_ref.cpu(), shape_low=est.shape(low["H"]).cpu(), spec_air=q_air.cpu(), spec_prim=qp.mean(0).cpu(), E=E, slot=est.slot.cpu(), src=est.src.cpu(), flip=est.flip.cpu(),
                        paths={k: v[keep].cpu() for k, v in rec.items()}, S=low["last"]["S"].cpu(), hu=s["hu"].cpu(), k=s["k"].cpu(), rho=s["rho"].cpu(), M=s["M"], b=s["b"], tally=ref["tally"], mcp=mcp.cpu(), detp=det.cpu(), pairs=s["pairs"].cpu(), views=s["views"].cpu(),
                        omega=ref["last"]["omega"]), os.path.join(a.out, "sim.pt"))
    json.dump(out, open(os.path.join(a.out, "sim.json"), "w"), indent=1, default=float); log("sim done")


def grad():
    from ct_laboratory.physics.xray.scatter.monte_carlo.model import path_score_backproject
    s = setup(1e9); mc = s["mc"]; sysm = s["system"](mc); k, rho, hu, v = s["k"], s["rho"], s["hu"], s["vox"]; mc.set_object(k, rho, s["M"], s["b"]); out = dict(args=vars(a)); nx, ny, nz = rho.shape
    X, Y, Z = torch.meshgrid(*[(torch.arange(n, device=dev) - (n - 1) / 2) * v for n in (nx, ny, nz)], indexing="ij"); body = rho > 0.05; slab = Z.abs() < 15
    masks = {"all tissue": body, "tissue within 15 mm of the detector plane": body & slab, "tissue more than 15 mm from the plane": body & ~slab, "bone": (k == list(TISSUES).index("bone")),
             "central 80 mm sphere": body & (X ** 2 + Y ** 2 + Z ** 2 < 40 ** 2), "lung": (k == list(TISSUES).index("lung"))}
    spec = mc.air_spectrum(dev)[0].cpu().numpy()
    def run(r, hist, seed, tag): return mc.mc.run(k, r, s["M"], s["b"], s["views"], s["pairs"], E, spec, histories=hist, seed=seed, tag=tag, keep_tally=False)
    def L_of(Lr): return float((Lr["rec"]["view"] >= 0).sum()) * Lr["weight"] / Lr["histories_per_source"]              # lit scattered photons per emitted photon of one source (summed over sources)
    # score-function gradient of L = total detected scatter, in 8 independent groups of the log
    t0 = time.time(); Lr = run(rho, 1e9, 11, "g0"); rec = Lr["rec"]; lit = (rec["view"] >= 0).float(); grp = torch.arange(len(lit), device=dev) % 8; gs = []
    for g in range(8): gs.append(path_score_backproject(rec, lit * (grp == g) * Lr["weight"] / Lr["histories_per_source"], k, rho, s["M"], s["b"], Lr["S"], mc.tissue_mu_rho))
    G = torch.stack(gs); gsum = G.sum(0); L0 = L_of(Lr); out["L0"] = L0; out["score_seconds"] = time.time() - t0; out["score_histories"] = 1e9; out["score_paths"] = int(lit.sum()); log("score gradient", out["score_seconds"], "s for", out["score_paths"], "paths")
    eps = 0.1; out["eps"] = eps; out["rows"] = []
    for name, m in masks.items():
        d = (G * (m * rho)[None]).sum((1, 2, 3)) * 8; sc_mean, sc_se = float(d.mean()), float(d.std() / math.sqrt(8)); Ls = []
        for sign in (1, -1):
            r2 = rho * (1 + sign * eps * m); acc = 0.0
            for j in range(4): acc += L_of(run(r2, 1e9, 100 + 10 * j + (sign > 0), "fd"))
            Ls.append(acc / 4)
        n_ph = L0 * Lr["histories_per_source"] * 4; fd = (Ls[0] - Ls[1]) / (2 * eps); fd_se = math.sqrt(2) * math.sqrt(L0 / (Lr["histories_per_source"] * 4)) / (2 * eps)
        row = dict(mask=name, voxels=int(m.sum()), score=sc_mean / L0, score_se=sc_se / L0, fd=fd / L0, fd_se=fd_se / L0); out["rows"].append(row); log(row)
    # autograd through XraySystem: primary (projector) and scatter (path scores) both reach the density
    rho_g = rho.clone().requires_grad_(True); mc.set_object(k, rho_g, s["M"], s["b"]); mc.histories = 2e8; coef = torch.as_tensor(s["coef"], dtype=torch.float32, device=dev)
    xb = torch.stack([s["P"].forward_project((rho_g * coef[:, bb][k.long()]).contiguous()).reshape(-1) for bb in range(2)], 1)
    q, _ = sysm.compute_q_stats(xb); y = sysm.detector_op(q); loss = -torch.log(y).sum(); loss.backward(); g_all = rho_g.grad.clone()
    out["autograd"] = dict(loss=float(loss), grad_norm=float(g_all.norm()), grad_finite=bool(torch.isfinite(g_all).all()), mc_calls=mc.calls)
    sc = mc(xb.detach()); sc.sum().backward(); log("autograd through XraySystem:", out["autograd"])
    torch.save(dict(gsum=gsum.cpu(), g_all=g_all.cpu(), rho=rho.cpu(), k=k.cpu(), hu=hu.cpu(), vox=v), os.path.join(a.out, "grad.pt")); json.dump(out, open(os.path.join(a.out, "grad.json"), "w"), indent=1, default=float); log("grad done")


def orders():
    """scatter field split by number of scatter events (1, 2, 3, 4 or more) and, for single scatter, Compton / Rayleigh"""
    s = setup(1e9); mc, xb = s["mc"], s["xb"]; sysm = s["system"](mc); mc.set_object(s["k"], s["rho"], s["M"], s["b"]); nview = s["views"].shape[0]; shp = (nview, RING["n_u"], RING["n_v"]); est = mc.estimator
    with torch.no_grad():
        q_air = mc.air_spectrum(dev)[0]; qp = sysm.object_attenuator(sysm.filter_op(sysm.emission_op(torch.ones(xb.shape[0], 1, len(E), device=dev))), xb)[:, 0]; prim = qp.sum(-1).reshape(shp)
        spec = q_air.cpu().numpy(); nrun = max(1, int(round(a.high / 1e9))); acc = {}; hps = 0.0
        for r in range(nrun):
            L = mc.mc.run(s["k"], s["rho"], s["M"], s["b"], s["views"], s["pairs"], E, spec, histories=1e9, seed=2001 + r, tag="orders", keep_tally=False); rec = L["rec"]; mc.last = L; hps += L["histories_per_source"]
            sel = {"1": rec["nsc"] == 1, "2": rec["nsc"] == 2, "3": rec["nsc"] == 3, "4+": rec["nsc"] >= 4, "1 Compton": (rec["nsc"] == 1) & (rec["ray"] == 0), "1 Rayleigh": (rec["nsc"] == 1) & (rec["ray"] == 1)}
            for kk, m in sel.items(): K, _ = mc.histograms(rec, m); acc[kk] = acc.get(kk, 0) + K * L["weight"]
            log("run", r + 1, "of", nrun)
        scale = (mc.emitted_photons(dev) * q_air.sum() / hps)[:, None, None]; f = {kk: (est.field(K, (est.sigma_source * 0.25, 4.0, 2.0)) * scale) for kk, K in acc.items()}
        tot = f["1"] + f["2"] + f["3"] + f["4+"]; out = dict(args=vars(a), share={kk: float(v.sum() / tot.sum()) for kk, v in f.items()}, spr_total=float(tot.sum() / prim.sum()), spr_median_ray=float((tot / prim).median())); log(out)
        torch.save(dict(prim=prim.cpu(), slot=est.slot.cpu(), src=est.src.cpu(), flip=est.flip.cpu(), air=float(q_air.sum()), **{"o_" + kk: v.cpu() for kk, v in f.items()}), os.path.join(a.out, "orders.pt")); json.dump(out, open(os.path.join(a.out, "orders.json"), "w"), indent=1, default=float)


def tomo():
    """Scatter tomography (after Geva et al. 2018): density of the irradiated slab from PURE SCATTER, i.e. the signal of the modules outside each
    source's primary fan, by stochastic gradient descent through the Monte Carlo scatter model (path-score gradient).
    Unknown: one 2D density image (constant over the slab |z| < 15 mm) inside the body outline, material = soft tissue everywhere (no knowledge of
    lung or bone).  Known: the body outline, everything outside the outline (couch) and the anatomy outside the slab."""
    from ct_laboratory.physics.xray.scatter.monte_carlo.model import path_score_backproject
    from ct_laboratory.physics.xray.scatter.monte_carlo.mcgpu import ring_panels
    s = setup(a.tomo_hist); mc = s["mc"]; sysm = s["system"](mc); k_true, rho_true, v = s["k"], s["rho"], s["vox"]; nx, ny, nz = rho_true.shape; spec = mc.air_spectrum(dev)[0].cpu().numpy()
    G = ring_panels(s["views"], s["pairs"]); ns, npan = G["view_of"].shape; BU, BV = 8, 2; fu, fv = RING["n_u"] // BU, RING["n_v"] // BV; nb = ns * npan * BU * BV
    def counts(rec, sel):                                                             # scattered photons per bin of the modules OUTSIDE the primary fan
        m = ((rec["view"] < 0) | (a.panels == "all")) & sel; idx = ((rec["src"][m] * npan + rec["panel"][m]) * BU + rec["iu"][m] // fu) * BV + rec["iv"][m] // fv
        return torch.zeros(nb, device=dev).index_add_(0, idx, torch.ones(len(idx), device=dev)), m, idx
    def run(k, r, hist, seed): return mc.mc.run(k, r, s["M"], s["b"], s["views"], s["pairs"], E, spec, histories=hist, seed=seed, tag=a.tag, keep_tally=False)
    # --- data: expected scatter of the true object (10 runs of 1e9)
    meas = 0.0; hps = 0.0
    for r in range(10): L = run(k_true, rho_true, 1e9, 5001 + r); c, _, _ = counts(L["rec"], torch.ones_like(L["rec"]["view"], dtype=torch.bool)); meas = meas + c * L["weight"]; hps += L["histories_per_source"]
    meas = meas / hps; use = meas > 0.2 * meas[meas > 0].median(); log("data:", int(use.sum()), "bins, mean", float(meas[use].mean() * hps), "photons per bin in the reference")
    # --- unknowns
    z = (torch.arange(nz, device=dev) - (nz - 1) / 2) * v; slab = z.abs() < 15; truth2d = rho_true[:, :, slab].mean(2); from scipy import ndimage
    body = torch.as_tensor(ndimage.binary_fill_holes(ndimage.binary_opening((truth2d > 0.5).cpu().numpy(), iterations=2)), device=dev); lab, n = ndimage.label(body.cpu().numpy())
    body = torch.as_tensor(lab == (1 + np.argmax(ndimage.sum(body.cpu().numpy(), lab, range(1, n + 1)))), device=dev); body = torch.as_tensor(ndimage.binary_dilation(body.cpu().numpy(), iterations=1), device=dev)
    soft = list(TISSUES).index("soft_tissue"); k_mod = k_true.clone(); k_mod[:, :, slab] = torch.where(body[:, :, None], torch.full_like(k_mod[:, :, slab], soft), k_mod[:, :, slab])
    B = a.block; up = lambda c: c.repeat_interleave(B, 0).repeat_interleave(B, 1)[:nx, :ny]; bodyc = F.avg_pool2d(body.float()[None, None], B, ceil_mode=True)[0, 0] > 0.25; truthc = up(F.avg_pool2d(truth2d[None, None], B, ceil_mode=True)[0, 0])
    thc = torch.zeros_like(bodyc, dtype=torch.float32); mom = torch.zeros_like(thc); hist_log = []; snaps = {}       # unknowns: log density on B x B voxel blocks (the per-voxel path-score gradient is too noisy to drive single voxels)
    def volume(th): r = rho_true.clone(); r[:, :, slab] = torch.where(body[:, :, None], torch.exp(th)[:, :, None].expand(-1, -1, int(slab.sum())), r[:, :, slab]); return r.clamp(0.0012, 3.0)
    for it in range(a.iters + 1):
        theta = up(thc); rho = volume(theta); t0 = time.time(); L = run(k_mod, rho, a.tomo_hist, 9001 + it); rec = L["rec"]; half = torch.arange(len(rec["view"]), device=dev) % 2 == 0; c = 2 * L["weight"] / L["histories_per_source"]
        KA, mA, iA = counts(rec, half); KB, mB, iB = counts(rec, ~half); rA = torch.where(use, (KA * c - meas) / meas.clamp_min(1e-30), torch.zeros_like(meas)); rB = torch.where(use, (KB * c - meas) / meas.clamp_min(1e-30), torch.zeros_like(meas))
        loss = float((rA * rB).sum() / use.sum()); err = float(((torch.exp(theta) - truth2d)[body] ** 2).mean().sqrt()); bias = float((torch.exp(theta) - truth2d)[body].mean()); errc = float(((torch.exp(theta) - truthc)[body] ** 2).mean().sqrt())
        hist_log.append(dict(it=it, loss=loss, rmse=err, rmse_block=errc, bias=bias, sec=time.time() - t0)); log(hist_log[-1])
        if it % 10 == 0 or it == a.iters: snaps[it] = torch.exp(theta).cpu().clone(); torch.save(dict(snaps=snaps, truth=truth2d.cpu(), truthc=truthc.cpu(), body=body.cpu(), log=hist_log, hu=s["hu"][:, :, slab].mean(2).cpu(), vox=v), os.path.join(a.out, a.tag + ".pt"))
        if it == a.iters: break
        # cross-fitted gradient: the residual of one half weights the path scores of the other half (unbiased for the squared residual)
        w = torch.zeros(len(half), device=dev); gA = rA / meas.clamp_min(1e-30) * c / use.sum(); gB = rB / meas.clamp_min(1e-30) * c / use.sum(); w[mA] = gB[iA]; w[mB] = gA[iB]
        g = path_score_backproject(rec, w, k_mod, rho, s["M"], s["b"], L["S"], mc.tissue_mu_rho); gth = (g * rho)[:, :, slab].sum(2) * body
        gc = F.avg_pool2d(gth[None, None], B, ceil_mode=True)[0, 0] * B * B * bodyc; mom = 0.8 * mom + gc; lr = a.lr * (0.2 ** (it / a.iters))
        thc = thc - lr * mom / mom[bodyc].pow(2).mean().sqrt().clamp_min(1e-30)                           # one global step size: no per-unknown normalisation of a noisy gradient
        sm = F.avg_pool2d((thc * bodyc)[None, None], 3, 1, 1)[0, 0] / F.avg_pool2d(bodyc.float()[None, None], 3, 1, 1)[0, 0].clamp_min(1e-6)
        thc = (torch.where(bodyc, 0.97 * thc + 0.03 * sm, thc)).clamp(math.log(0.02), math.log(2.5))
    log("tomo done")


if __name__ == "__main__":
    dict(prep=prep, sim=sim, grad=grad, orders=orders, tomo=tomo)[a.stage]()
