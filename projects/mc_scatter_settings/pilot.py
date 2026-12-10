"""One-patient pilot: which Monte Carlo settings does the hybrid scatter simulation need?

    python pilot.py mc       --prep prep.pt --out OUT      MC-GPU runs: a high-count pool and low-count runs (independent seeds)
    python pilot.py analyze  --out OUT                     convergence, smoothness-prior sweep, low-count error, scatter spectrum
    python pilot.py fbp      --out OUT                     ramp FBP of the reference and of each low-count estimate: error in HU

Geometry: the study ring, one rotation at the centre of the volume, --n_source sources (default 200).
Object: tissue model of one CT-RATE patient (prep.pt from studies/scatter_mc/demo.py prep).

How the error is measured without a converged reference
    The per-pixel scatter count of a run is Poisson.  For an estimate f made from runs A and an INDEPENDENT pool B with raw rate T (counts per
    history) and h_B histories per source,   E (f - T)^2 = E (f - lambda)^2 + lambda / h_B ,   so
        mse(f) = mean((f - T)^2) - mean(T) / h_B
    is an unbiased estimate of the error of f against the true expectation lambda (smoothing bias + noise), whatever the noise left in B.
    The same with weights (scale / (primary + scatter))^2 gives the error of the line integral.
"""
import argparse, json, math, os, time
import numpy as np, torch

p = argparse.ArgumentParser(); p.add_argument("stage"); p.add_argument("--prep", default="prep.pt"); p.add_argument("--out", default="out"); p.add_argument("--n_source", type=int, default=200)
p.add_argument("--kvp", type=float, default=120.0); p.add_argument("--al_mm", type=float, default=2.5); p.add_argument("--gos_mm", type=float, default=0.5); p.add_argument("--photons", type=float, default=2.3e6)
p.add_argument("--pool_runs", type=int, default=60, help="high-count pool: runs of --pool_hist histories; the first third is pool A, the rest pool B")
p.add_argument("--pool_hist", type=float, default=1e9); p.add_argument("--low", default="2e7,5e7,1e8,2e8,5e8"); p.add_argument("--low_seeds", type=int, default=4)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; t00 = time.time(); E = np.arange(0.5, 150, 1.0)
def log(*s): print(f"[{time.time() - t00:6.0f}s]", *s, flush=True)
SIG_S_DEG = (0.0, 0.9, 1.8, 3.6, 7.2, 14.4, 28.8); SIG_U = (0.0, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0); SIG_V = (0.0, 2.0, 4.0, 8.0, 16.0, 1e3)


def setup():
    from ct_laboratory.pipeline.static_ring import RING, ring_views
    from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
    from ct_laboratory.physics.xray.materials import PECSBasis
    from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
    from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
    from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
    from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
    from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, MCGPU, MonteCarloScatterModel
    from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem
    d = torch.load(a.prep, weights_only=False); hu = d["hu"].to(dev); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]
    tissue = TissueModel(E); k, rho = tissue.classify(hu, lab, d["names"]); M = torch.diag(torch.tensor([v, v, v])); b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -(nz - 1) / 2 * v])
    views, pairs = ring_views(a.n_source, RING, dev); P = VoxelProjector3D(nx, ny, nz, M, b, views, device=dev, backend="cuda", cache="none")
    Et = torch.as_tensor(E, dtype=torch.float32, device=dev); src = SpekpyXraySource(kvp=a.kvp, dk=1.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, a.al_mm).to(dev)
    basis = PECSBasis(E).to(dev); spec = flt(src(torch.ones(1, 1, len(E), device=dev)))[0, 0].cpu().numpy(); coef, _ = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=spec)
    xb = torch.stack([P.forward_project(img.contiguous()).reshape(-1) for img in tissue.basis_images(k, rho, coef)], 1)
    mc = MonteCarloScatterModel(views, pairs, RING["n_u"], RING["n_v"], RING["pitch_u"], RING["pitch_v"], E, histories=1e8, mcgpu=MCGPU(work=os.path.join(a.out, "mc")))
    sysm = XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, a.gos_mm).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=mc, target_counts=a.photons).to(dev)
    mc.set_object(k, rho, M, b); shp = (views.shape[0], RING["n_u"], RING["n_v"])
    with torch.no_grad():
        q_air = mc.air_spectrum(dev)[0]; qp = sysm.object_attenuator(sysm.filter_op(sysm.emission_op(torch.ones(xb.shape[0], 1, len(E), device=dev))), xb)[:, 0]          # primary photons [ray, E]
        resp = sysm.detector_op(sysm.interaction_op(torch.eye(len(E), device=dev)[:, None, :])).reshape(-1)                                                       # detector signal of ONE photon of energy E (air = 1)
        prim_n = qp.sum(-1).reshape(shp); prim_y = (qp @ resp).reshape(shp)
    return dict(mc=mc, k=k, rho=rho, M=M, b=b, views=views, pairs=pairs, q_air=q_air, resp=resp, prim_n=prim_n, prim_y=prim_y, shp=shp, qp_mean=qp.mean(0), body=(xb.sum(1).reshape(shp) > 0))


def one_run(s, hist, seed, tag):
    """-> K, KA (even records), R = sum of detector response over the scattered photons [view, u, v]; energy histograms; meta"""
    mc = s["mc"]; spec = s["q_air"].cpu().numpy(); L = mc.mc.run(s["k"], s["rho"], s["M"], s["b"], s["views"], s["pairs"], E, spec, histories=hist, seed=seed, tag=tag, keep_tally=False); mc.last = L
    rec = L["rec"]; m = rec["view"] >= 0; nv, nu, nw = s["shp"]; est = mc.estimator; w = L["weight"]; view = rec["view"][m]; flat = (view * nu + rec["iu"][m]) * nw + rec["iv"][m]; eb = mc._ebin(rec["e"][m]); one = torch.ones(len(flat), device=dev)
    K = torch.zeros(nv * nu * nw, device=dev).index_add_(0, flat, one); half = (torch.arange(len(flat), device=dev) % 2 == 0).float(); KA = torch.zeros_like(K).index_add_(0, flat, half)
    R = torch.zeros_like(K).index_add_(0, flat, s["resp"][eb]); nE = len(E)
    def hist2(idx, n): return torch.zeros(n * nE, device=dev).index_add_(0, idx * nE + eb, one).reshape(n, nE).cpu().numpy() * w
    H = dict(slot=hist2(est.slot[view], est.n_slot), row=hist2(rec["iv"][m], nw), order=hist2((rec["nsc"][m].clamp(1, 4) - 1), 4), srcgrp=hist2(est.src[view] * 8 // est.n_source, 8))
    meta = dict(hist=hist, seed=seed, hps=L["histories_per_source"], weight=w, seconds=L["seconds"], detected=int(L["detected"]), lit=float(K.sum()) * w, omega=L["omega"])
    return (K * w).reshape(s["shp"]), (KA * w).reshape(s["shp"]), (R * w).reshape(s["shp"]), H, meta


def mc_stage():
    s = setup(); log("setup done; views", s["shp"], "primary photons per ray: air", float(s["q_air"].sum()), "median", float(s["prim_n"].median()))
    metas = []; nA = a.pool_runs // 3; acc = {}; snaps = {}
    def add(name, K, R, H, hps):
        c = acc.setdefault(name, dict(K=0, R=0, hps=0.0, H=None)); c["K"] = c["K"] + K; c["R"] = c["R"] + R; c["hps"] += hps; c["H"] = H if c["H"] is None else {k: c["H"][k] + H[k] for k in H}
    for r in range(a.pool_runs):
        K, KA, R, H, me = one_run(s, a.pool_hist, 1001 + r, "pool"); me["pool"] = "A" if r < nA else ("B1" if (r - nA) % 2 == 0 else "B2"); metas.append(me); add(me["pool"], K, R, H, me["hps"])
        if r < nA and (r + 1) in (1, 2, 5, 10, nA): snaps[r + 1] = (acc["A"]["K"].clone().cpu(), acc["A"]["hps"])
        log(f"pool run {r + 1}/{a.pool_runs} ({me['pool']}): {me['seconds']:.1f} s, {me['detected']:.3g} detected, {me['lit']:.3g} on lit pixels, weight {me['weight']:.3f}")
        if r == 0: omega = me["omega"]
    low = {}
    for h in [float(x) for x in a.low.split(",")]:
        for j in range(a.low_seeds):
            K, KA, R, H, me = one_run(s, h, 1 + j + int(h) % 9973, "low"); me["pool"] = "low"; metas.append(me); low[(h, j)] = dict(K=K.cpu(), KA=KA.cpu(), hps=me["hps"]); log(f"low {h:.0e} seed {j}: {me['seconds']:.1f} s, {me['lit']:.3g} on lit pixels")
    mc = s["mc"]; em = mc.emitted_photons(dev)                                                # photons emitted into the beam per ray-in-air photon [view]
    for m in metas: m["omega"] = None
    torch.save(dict(args=vars(a), metas=metas, pools={k: dict(K=v["K"].cpu(), R=v["R"].cpu(), hps=v["hps"], H=v["H"]) for k, v in acc.items()}, snaps=snaps, low=low, em=em.cpu(), n_air=float(s["q_air"].sum()),
                    prim_n=s["prim_n"].cpu(), prim_y=s["prim_y"].cpu(), resp=s["resp"].cpu(), q_air=s["q_air"].cpu(), qp_mean=s["qp_mean"].cpu(), body=s["body"].cpu(), views=s["views"].cpu(), pairs=s["pairs"].cpu(), E=E), os.path.join(a.out, "runs.pt"))
    log("mc stage done")


def analyze():
    from ct_laboratory.pipeline.static_ring import RING
    from ct_laboratory.physics.xray.scatter.monte_carlo import ScatterFieldEstimator
    d = torch.load(os.path.join(a.out, "runs.pt"), weights_only=False); views, pairs = d["views"].to(dev), d["pairs"].to(dev); est = ScatterFieldEstimator(views, pairs, RING["n_u"], RING["n_v"]).to(dev); ns = est.n_source
    P = {k: dict(K=v["K"].to(dev), R=v["R"].to(dev), hps=v["hps"], H=v["H"]) for k, v in d["pools"].items()}; out = dict(args=d["args"], n_source=ns)
    KB = P["B1"]["K"] + P["B2"]["K"]; hB = P["B1"]["hps"] + P["B2"]["hps"]; T = KB / hB                                   # held-out target rate per history of one source
    scale = (d["em"].to(dev) * d["n_air"])[:, None, None]                                                                # rate -> photons per ray at the study exposure
    prim = d["prim_n"].to(dev); body = d["body"].to(dev); sig = lambda sd, su, sv: (sd / 360.0 * ns, su, sv)
    S_ref_s = est.field((P["A"]["K"] + KB) / (P["A"]["hps"] + hB), sig(3.6, 12.0, 4.0)) * scale                           # smooth scatter, only for the weights and the ratios below
    wl = (scale / (prim + S_ref_s)) ** 2 * body                                                                          # weights: error of the line integral, rays through the body
    def risk(f):                                                                                                         # f: rate estimate.  -> relative rms error of the field, rms error of the line integral
        mse = ((f - T) ** 2).mean() - T.mean() / hB; msl = (wl * (f - T) ** 2).sum() / body.sum() - (wl * T).sum() / body.sum() / hB
        return float(mse.clamp_min(0).sqrt() / T.mean()), float(msl.clamp_min(0).sqrt())
    out["scatter"] = dict(photons_per_ray_mean=float((T * scale).mean()), spr_total=float((T * scale).sum() / prim.sum()), spr_body_median=float((S_ref_s / prim)[body].median()), spr_body_p95=float((S_ref_s / prim)[body].quantile(0.95)),
                          counts_per_pixel_per_1e9=float(T.mean() * 1e9 / ns), body_fraction=float(body.float().mean()), pool_B_histories=hB * ns, pool_A_histories=P["A"]["hps"] * ns)
    log("scatter", out["scatter"])
    # --- 1. the smoothness prior at every count level: all bandwidths
    levels = {}
    for (h, j), v in d["low"].items(): levels.setdefault(h, []).append((v["K"].to(dev) / v["hps"], v["KA"].to(dev), (v["K"] - v["KA"]).to(dev), v["hps"]))
    for n, (K, hps) in d["snaps"].items(): levels.setdefault(n * d["args"]["pool_hist"], []).append((K.to(dev) / hps, None, None, hps))
    sweep = {}; best = {}
    for h in sorted(levels):
        rows = []
        for sd in SIG_S_DEG:
            for su in SIG_U:
                for sv in SIG_V:
                    r = [risk(est.field(f, sig(sd, su, sv))) for f, _, _, _ in levels[h]]; rows.append((sd, su, sv, float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r]))))
        sweep[h] = rows; bf = min(rows, key=lambda q: q[3]); bl = min(rows, key=lambda q: q[4]); raw = [q for q in rows if q[:3] == (0.0, 0.0, 0.0)][0]
        best[h] = dict(best_field=bf, best_line=bl, raw=raw, default=risk_default(est, levels[h], risk))
        # what can be chosen from the low-count run alone: held-out Poisson likelihood on its two halves
        if levels[h][0][1] is not None:
            f, KA_, KB_, hps = levels[h][0]; cv = []
            for sd in SIG_S_DEG[1:]:
                for su in SIG_U[1:]:
                    for sv in SIG_V[1:]:
                        l1 = est.field(KA_, sig(sd, su, sv)).clamp_min(1e-30); l2 = est.field(KB_, sig(sd, su, sv)).clamp_min(1e-30)
                        cv.append((sd, su, sv, float((torch.xlogy(KB_, KB_ / l1) - KB_ + l1).mean() + (torch.xlogy(KA_, KA_ / l2) - KA_ + l2).mean())))
            c = min(cv, key=lambda q: q[3]); best[h]["heldout_choice"] = c[:3]; best[h]["heldout_choice_error"] = [q for q in rows if q[:3] == c[:3]][0][3:]
        log(f"{h:.0e} histories: raw {raw[3]:.3f} | best field {bf[:3]} -> {bf[3]:.4f} (line integral {bf[4]:.5f}) | best line {bl[:3]} -> {bl[4]:.5f} | held-out choice {best[h].get('heldout_choice')} -> {best[h].get('heldout_choice_error')}")
    out["sweep"] = {f"{h:.0e}": v for h, v in sweep.items()}; out["best"] = {f"{h:.0e}": v for h, v in best.items()}
    # --- 2. convergence of the high-count reference itself: raw, binned, lightly smoothed (pool A = estimate, pool B = target)
    fA = P["A"]["K"] / P["A"]["hps"]; conv = {}
    for name, sg in (("raw", (0.0, 0.0, 0.0)), ("u3_v2", (0.0, 3.0, 2.0)), ("s0.9_u3_v2", (0.9, 3.0, 2.0)), ("s1.8_u6_v4", (1.8, 6.0, 4.0)), ("s3.6_u12_v4", (3.6, 12.0, 4.0)), ("s3.6_u24_v8", (3.6, 24.0, 8.0))):
        conv[name] = {f"{n * d['args']['pool_hist']:.0e}": risk(est.field(K.to(dev) / hps, sig(*sg))) for n, (K, hps) in d["snaps"].items()}
    out["convergence"] = conv; out["raw_histories_for_1pct_per_pixel"] = float(1e4 / (T.mean() / ns)); log("convergence (field error, line error):", json.dumps(conv)); log("raw per-pixel 1 % needs", f"{out['raw_histories_for_1pct_per_pixel']:.2e}", "histories per rotation")
    # --- 3. spectrum of the scatter: is one spectrum for the whole detector enough?
    hall = P["A"]["hps"] + hB; Kall = (P["A"]["K"] + KB) / hall; Rall = (P["A"]["R"] + P["B1"]["R"] + P["B2"]["R"]) / hall; sg = sig(1.8, 6.0, 4.0); Ks, Rs = est.field(Kall, sg), est.field(Rall, sg); resp = d["resp"].to(dev)      # rates per history; resp = d["resp"].to(dev)
    H = {k: torch.as_tensor(P["A"]["H"][k] + P["B1"]["H"][k] + P["B2"]["H"][k], dtype=torch.float32, device=dev) for k in P["A"]["H"]}; Et = torch.as_tensor(d["E"], dtype=torch.float32, device=dev)
    mean_e = {k: ((v @ Et) / v.sum(1)).cpu().tolist() for k, v in H.items()}; mean_r = {k: ((v @ resp) / v.sum(1)) for k, v in H.items()}
    g = float(Rall.sum() / Kall.sum()); r_slot = mean_r["slot"][est.slot][:, None, None]; r_row = mean_r["row"][None, None, :]; local = Rs / Ks.clamp_min(1e-30)
    py = d["prim_y"].to(dev)                                                                                             # primary detector signal (air = 1); scatter signal = rate * response * scale
    def sp_err(rbar):
        e = Ks * rbar - Rs; q = (Ks * rbar / Rs)[body]
        return dict(signal_rel_rms=float((e ** 2).mean().sqrt() / Rs.mean()), ratio_p05=float(q.quantile(0.05)), ratio_p95=float(q.quantile(0.95)),
                    line_integral_rms=float((torch.log((py + Ks * rbar * scale) / (py + Rs * scale))[body] ** 2).mean().sqrt()))
    out["spectrum"] = dict(mean_energy_keV=dict(primary_air=float((d["q_air"].to(dev) @ Et) / d["q_air"].sum()), primary_behind_patient=float((d["qp_mean"].to(dev) @ Et) / d["qp_mean"].sum()),
                                                scatter_all=float((H["slot"].sum(0) @ Et) / H["slot"].sum()), **{"by_" + k: v for k, v in mean_e.items()}),
                           response_per_photon=dict(global_=g, by_slot=mean_r["slot"].cpu().tolist(), by_row=mean_r["row"].cpu().tolist(), by_order=mean_r["order"].cpu().tolist(), by_srcgrp=mean_r["srcgrp"].cpu().tolist(),
                                                    local_p01=float(local[body].quantile(0.01)), local_p50=float(local[body].median()), local_p99=float(local[body].quantile(0.99))),
                           scatter_signal_share_of_primary_median=float((Rs * scale / py)[body].median()),
                           one_spectrum=sp_err(g), spectrum_by_slot=sp_err(r_slot), spectrum_by_slot_and_row=sp_err(r_slot * r_row / g))
    log("spectrum:", json.dumps(out["spectrum"]["mean_energy_keV"])[:400]); log("one spectrum", out["spectrum"]["one_spectrum"], "| by slot", out["spectrum"]["spectrum_by_slot"], "| slot x row", out["spectrum"]["spectrum_by_slot_and_row"])
    # --- timing
    ms = d["metas"]; out["timing"] = {f"{h:.0e}": float(np.mean([m["seconds"] for m in ms if m["hist"] == h])) for h in sorted({m["hist"] for m in ms})}; log("seconds per run:", out["timing"])
    # --- for the figures: one source's arc image at several counts
    sI = ns // 4; arc = lambda f: est.to_arc(f)[sI].cpu(); h0 = sorted(levels)
    b2 = best.get(2e8, best[h0[0]])["best_field"][:3]
    torch.save(dict(arc_target=arc(T * scale), arc_ref=arc(S_ref_s), arc_prim=arc(prim), arcs={f"{h:.0e}": dict(raw=arc(levels[h][0][0] * scale), best=arc(est.field(levels[h][0][0], sig(*best[h]["best_field"][:3])) * scale)) for h in h0},
                    local_resp=est.to_arc(local)[sI].cpu(), H={k: v.cpu() for k, v in H.items()}, E=d["E"], q_air=d["q_air"], qp_mean=d["qp_mean"], resp=d["resp"], source=sI), os.path.join(a.out, "analysis.pt"))
    json.dump(out, open(os.path.join(a.out, "analysis.json"), "w"), indent=1, default=float); log("analysis done")


def fbp():
    """What the scatter-estimate error does to an image: ramp FBP of -log(signal) for one rotation, slice at the ring plane.
    truth = primary + pooled high-count scatter;  estimates = primary + low-count scatter field (best bandwidths of that count level);  also no scatter at all."""
    from ct_laboratory.pipeline.static_ring import RING
    from ct_laboratory.pipeline.generative import RampFBP
    from ct_laboratory.physics.xray.scatter.monte_carlo import ScatterFieldEstimator
    d = torch.load(os.path.join(a.out, "runs.pt"), weights_only=False); an = json.load(open(os.path.join(a.out, "analysis.json"))); views, pairs = d["views"].to(dev), d["pairs"].to(dev)
    est = ScatterFieldEstimator(views, pairs, RING["n_u"], RING["n_v"]).to(dev); ns = est.n_source; sig = lambda sd, su, sv: (sd / 360.0 * ns, su, sv); scale = (d["em"].to(dev) * d["n_air"])[:, None, None]; py = d["prim_y"].to(dev)
    P = d["pools"]; Kall = sum(P[k]["K"] for k in P).to(dev); Rall = sum(P[k]["R"] for k in P).to(dev); hall = sum(P[k]["hps"] for k in P); g = float(Rall.sum() / Kall.sum())
    ref = est.field(Rall / hall, sig(1.8, 6.0, 4.0)) * scale                                                              # scatter SIGNAL of the reference (its own local spectrum)
    r_slot = (torch.as_tensor(sum(P[k]["H"]["slot"] for k in P), dtype=torch.float32, device=dev) @ d["resp"].to(dev)) / torch.as_tensor(sum(P[k]["H"]["slot"] for k in P), dtype=torch.float32, device=dev).sum(1)
    R_ = RampFBP(n_source=ns); R_.prepare(1, dev)
    def img(y): return R_.sample((-torch.log(y)).reshape(1, -1))[:, :, 0]                                              # projector pixel order is [view, u, v]: no transpose
    x_ref = img(py + ref); body = x_ref > -500; out = {}; imgs = dict(reference=x_ref.cpu(), no_scatter=img(py).cpu())
    def err(x): e = (x - x_ref)[body]; return dict(rms_hu=float((e ** 2).mean().sqrt()), mean_hu=float(e.mean()), p99_abs_hu=float(e.abs().quantile(0.99)))
    out["no scatter in the model"] = err(img(py)); out["reference, one spectrum"] = err(img(py + est.field(Kall / hall, sig(1.8, 6.0, 4.0)) * g * scale)); out["reference, spectrum by arc position"] = err(img(py + est.field(Kall / hall, sig(1.8, 6.0, 4.0)) * r_slot[est.slot][:, None, None] * scale))
    out["constant scatter (mean of the reference)"] = err(img(py + ref.mean()))
    lv = {}
    for (h, j), v in d["low"].items(): lv.setdefault(h, []).append(v["K"].to(dev) / v["hps"])
    for n, (K, hps) in d["snaps"].items(): lv.setdefault(n * d["args"]["pool_hist"], []).append(K.to(dev) / hps)
    for h in sorted(lv):
        b = an["best"][f"{h:.0e}"]["best_line"][:3]; xs = [img(py + est.field(f, sig(*b)) * r_slot[est.slot][:, None, None] * scale) for f in lv[h]]; e = [err(x) for x in xs]
        out[f"low count {h:.0e}"] = dict(bandwidths=b, **{k: float(np.mean([q[k] for q in e])) for k in e[0]}); imgs[f"{h:.0e}"] = xs[0].cpu()
        xr = img(py + lv[h][0] * g * scale + 1e-12); out[f"low count {h:.0e}, no smoothing"] = err(xr); imgs[f"raw_{h:.0e}"] = xr.cpu()
    # the virtual clinical trial model on the same object and ring: monoenergetic line integrals, Poisson noise, no scatter
    from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
    from ct_laboratory.pipeline.simulators import hu_to_mu
    pr = torch.load(a.prep, weights_only=False); hu = pr["hu"].to(dev).float(); nx, ny, nz = hu.shape; v = pr["vox"]; M = torch.diag(torch.tensor([v, v, v])); b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -(nz - 1) / 2 * v])
    Pj = VoxelProjector3D(nx, ny, nz, M, b, views, device=dev, backend="cuda", cache="none"); yv = torch.exp(-Pj.forward_project(hu_to_mu(hu, R_.mu_water).contiguous())).reshape(py.shape); torch.manual_seed(0)
    I0 = float(d["n_air"]); noisy = lambda y: (torch.poisson(y * I0) / I0).clamp_min(0.5 / I0)                                 # y is the signal with air = 1; I0 photons per pixel in air at full dose
    imgs.update(truth=hu[:, :, nz // 2].cpu(), truth_vox=v, vct=img(yv).cpu(), vct_noisy=img(noisy(yv)).cpu(), reference_noisy=img(noisy(py + ref)).cpu(), no_scatter_noisy=img(noisy(py)).cpu(), dx=R_.dx)
    out["photons per pixel in air"] = I0
    for k, v in out.items(): log(k, v)
    json.dump(out, open(os.path.join(a.out, "fbp.json"), "w"), indent=1); torch.save(imgs, os.path.join(a.out, "fbp.pt")); log("fbp done")


def risk_default(est, lv, risk):
    r = [risk(est.field(f)) for f, _, _, _ in lv]; return (float(np.mean([x[0] for x in r])), float(np.mean([x[1] for x in r])))


if __name__ == "__main__":
    {"mc": mc_stage, "analyze": analyze, "fbp": fbp}[a.stage]()
