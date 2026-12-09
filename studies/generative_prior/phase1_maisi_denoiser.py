"""Phase 1: is the pretrained MAISI v2 prior a useful PIXEL-domain denoiser?

For one CT volume (reference = original rotating CT on the 0.75 mm grid) and a set of corruptions
    pixel   x = ref + sigma n             (white Gaussian, sigma in HU)
    streak  x = ref + a (recon - ref)     (real 20-source residuals of the iterative / FBP reconstructions)
measure
    latent noise   e = E(x) - E(ref): std per channel relative to the latent signal, excess kurtosis, lag-1 spatial correlation
                   -> matched rectified-flow time t_eff = s / (1 + s), s = std(e) / std(E(ref))
    MAISI naive    D( z + t v(z, t) ), z = (1 - t) E(x), at t_eff and at a small grid around it (oracle best t)
    MAISI diff     x + [D(denoised) - D(E(x))]   (cancels the static autoencoder error)
    baselines      autoencoder round trip D(E(ref)) (floor), Gaussian filter (oracle-best width), NLM per slice (oracle-best h)
errors vs ref in HU: lung window [-1350, 150] RMSE, body (ref > -200) RMSE, soft-tissue window [-160, 240] RMSE.
usage: phase1_maisi_denoiser.py <case_dir with reference/ and <arm>/ dicom> <out_dir> [weights_dir]
"""
import os, sys, glob, json, time, math, numpy as np, torch, torch.nn.functional as F
from ct_laboratory.pipeline.maisi import MAISIPrior

CASE_DIR, OUT = sys.argv[1], sys.argv[2]; WD = sys.argv[3] if len(sys.argv) > 3 else "/app/inputs/maisi"; os.makedirs(OUT, exist_ok=True); dev = "cuda"
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_series(d):
    import pydicom
    f = sorted(glob.glob(f"{d}/dicom/*.dcm")); return torch.from_numpy(np.stack([pydicom.dcmread(x).pixel_array.T.astype(np.float32) for x in f], 2))


ref = read_series(f"{CASE_DIR}/reference").to(dev); nz = ref.shape[2]; body = ref > -200
recons = {a: read_series(f"{CASE_DIR}/{a}").to(dev) for a in ("iterative_mAs16", "fbp_mAs16") if os.path.isdir(f"{CASE_DIR}/{a}")}
pr = MAISIPrior(WD, nz, device=dev); log("prior loaded, nz", nz, "nzp", pr.nzp)


def errs(x):
    w = lambda v, lo, hi: v.clamp(lo, hi)
    return dict(rmse_lung=((w(x, -1350, 150) - w(ref, -1350, 150)) ** 2).mean().sqrt().item(), rmse_body=((x - ref)[body] ** 2).mean().sqrt().item(),
                rmse_soft=((w(x, -160, 240) - w(ref, -160, 240)) ** 2).mean().sqrt().item())


def enc(hu): return pr.encode(pr.to_prior(hu))
def dec(z): return pr.from_prior(pr.decode(z), nz)


@torch.no_grad()
def denoise_latent(z, t):
    """one-step x0 estimate in latent space from a rectified-flow state at time t in (0, 1]."""
    zt = (1 - t) * z; return zt + t * pr.velocity(zt, t * 1000.0)


def gauss3(x, s):
    if s <= 0: return x
    k = int(3 * s) * 2 + 1; g = torch.exp(-0.5 * ((torch.arange(k, device=x.device) - k // 2) / s) ** 2); g = (g / g.sum()).float(); p = k // 2; v = x[None, None]
    v = F.conv3d(F.pad(v, (0, 0, 0, 0, p, p), mode="replicate"), g.view(1, 1, k, 1, 1)); v = F.conv3d(F.pad(v, (0, 0, p, p, 0, 0), mode="replicate"), g.view(1, 1, 1, k, 1))
    v = F.conv3d(F.pad(v, (p, p, 0, 0, 0, 0), mode="replicate"), g.view(1, 1, 1, 1, k)); return v[0, 0]


def nlm(x, h, zsel):
    """per-slice NLM (skimage, CPU, parallel) on the selected slices only; returns those slices."""
    from skimage.restoration import denoise_nl_means
    from concurrent.futures import ProcessPoolExecutor
    a = ((x[:, :, zsel].clamp(-1350, 1650) + 1350) / 3000).cpu().numpy()
    with ProcessPoolExecutor(64) as ex: out = list(ex.map(_nlm1, [(a[:, :, k], h) for k in range(a.shape[2])]))
    return torch.from_numpy(np.stack(out, 2) * 3000 - 1350).to(dev)


def _nlm1(args):
    from skimage.restoration import denoise_nl_means
    im, h = args; return denoise_nl_means(im, patch_size=5, patch_distance=6, h=h, fast_mode=True)


z_ref = enc(ref); s_sig = z_ref.std(dim=(0, 2, 3, 4)); ae = dec(z_ref); floor = errs(ae); log("autoencoder floor", floor)
ka = int(nz * 0.70); crops = {"reference": ref[:, :, ka].cpu().numpy(), "ae_roundtrip": ae[:, :, ka].cpu().numpy()}
conds = [("pixel", f"sigma{s}", ref + s * torch.randn(ref.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(int(s)))) for s in (10, 25, 50, 100, 200, 400)]
for a, r in recons.items():
    for f in (0.5, 1.0): conds.append(("streak", f"{a.split('_')[0]}x{f}", ref + f * (r - ref)))
zsel = torch.arange(ka - 8, ka + 8, device=dev)          # NLM on 16 slices around the figure slice (CPU cost); compared with the others on the same slices
res = dict(floor=floor, case=CASE_DIR, nz=nz, conditions=[])
for kind, name, x in conds:
    t0 = time.time(); r = dict(kind=kind, name=name, input=errs(x)); ze = enc(x); e = ze - z_ref
    s = (e.std(dim=(0, 2, 3, 4)) / s_sig); en = (e - e.mean()) / e.std(); kurt = (en ** 4).mean().item() - 3
    lag = float(np.mean([(en[:, :, 1:] * en[:, :, :-1]).mean().item(), (en[:, :, :, 1:] * en[:, :, :, :-1]).mean().item(), (en[..., 1:] * en[..., :-1]).mean().item()]))
    se = s.mean().item(); teff = se / (1 + se); r["latent"] = dict(rel_std_per_channel=s.tolist(), t_eff=teff, excess_kurtosis=kurt, lag1_corr=lag)
    d_ex = dec(ze); best = None; r["maisi"] = []
    for t in sorted({round(v, 4) for v in (teff * 0.5, teff, teff * 1.5, teff * 2.0, min(0.95, teff * 3))}):
        if t <= 0: continue
        dn = dec(denoise_latent(ze, t)); e1 = errs(dn); e2 = errs(x + (dn - d_ex)); r["maisi"].append(dict(t=t, naive=e1, diff=e2))
        if best is None or e1["rmse_lung"] < best[0]: best = (e1["rmse_lung"], t, dn)
        if t == round(teff, 4): crops[f"{name}_maisi_teff"] = dn[:, :, ka].cpu().numpy(); crops[f"{name}_maisi_diff_teff"] = (x + dn - d_ex)[:, :, ka].cpu().numpy()
    r["maisi_best_t"] = best[1]; crops[f"{name}_input"] = x[:, :, ka].cpu().numpy(); crops[f"{name}_maisi_best"] = best[2][:, :, ka].cpu().numpy()
    gb = min(((errs(gauss3(x, sg)), sg) for sg in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)), key=lambda q: q[0]["rmse_lung"]); r["gauss_best"] = dict(width_vox=gb[1], **gb[0])
    crops[f"{name}_gauss_best"] = gauss3(x, gb[1])[:, :, ka].cpu().numpy()
    sub = lambda v: v[:, :, zsel]; e_sub = lambda v: dict(rmse_lung=((sub(v).clamp(-1350, 150) - sub(ref).clamp(-1350, 150)) ** 2).mean().sqrt().item())
    nb = None
    for h in (0.01, 0.02, 0.04, 0.08):
        y = nlm(x, h, zsel); e = ((y.clamp(-1350, 150) - sub(ref).clamp(-1350, 150)) ** 2).mean().sqrt().item()
        if nb is None or e < nb[0]: nb = (e, h, y)
    r["nlm_best_16slices"] = dict(h=nb[1], rmse_lung=nb[0]); r["same_16slices"] = dict(input=e_sub(x)["rmse_lung"], maisi_best=e_sub(best[2])["rmse_lung"], gauss_best=e_sub(gauss3(x, gb[1]))["rmse_lung"], ae_floor=e_sub(ae)["rmse_lung"])
    crops[f"{name}_nlm_best"] = nb[2][:, :, 8].cpu().numpy()
    res["conditions"].append(r); log(name, "t_eff %.3f" % teff, "input %.1f" % r["input"]["rmse_lung"], "maisi best %.1f (t %.3f)" % (best[0], best[1]), "gauss %.1f" % gb[0]["rmse_lung"], "nlm16 %.1f" % nb[0], "%.0f s" % (time.time() - t0))
    json.dump(res, open(f"{OUT}/phase1.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/phase1_crops.npz", **crops); log("PHASE1 DONE")
