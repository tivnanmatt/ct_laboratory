"""Step 2 - static CT simulation and reconstruction at every exposure of the sweep.

  simulate     StaticCTPoisson: a ring of N_SOURCE fixed x-ray sources, step-and-shoot (9 mm table step per rotation).
               line integrals p = A mu (computed once), then for each exposure
                   photons N ~ Poisson(I0 exp(-p)) + electronic noise,   I0 = 3.6e6 x (mAs per rotation) / N_SOURCE per pixel
                   measurement y = -log(N / I0)
  reconstruct  RECON=fbp (default)  RampFBP: Hann-apodised ramp filter along each source's detector arc, back projection, normalised by the
                                    response to a water cylinder.  One pass, no noise control: low exposures are very noisy.
               RECON=pls            PLSPCG, the study's method: penalised least squares  min_x 1/2 |A x - y|^2 + beta/2 |roughness of x|^2,
                                    24 preconditioned conjugate-gradient steps.  Smoother and more accurate, about 5 minutes per exposure.
  compare      RMSE, PSNR, SSIM against the reference image, in the lung window
Lower exposure = fewer photons = noisier measurement; the reconstruction settings are the same at every exposure, so the noise shows in the image.
The same thing for many patients, from a YAML file:   ctlab pipeline run /demo/sweep.yml   (see README)
Output: static_mAs<exposure>.npy per exposure, image_quality.json, sinogram.png
"""
import time, torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ct_laboratory.pipeline.simulators import StaticCTPoisson
from ct_laboratory.pipeline.reconstructors import PLSPCG
from ct_laboratory.pipeline.generative import RampFBP
from ct_laboratory.pipeline.metrics import RMSE, PSNR, SSIM
from ct_laboratory.pipeline.core import _seed
from demo_common import CASE, OUT, RECON, EXPOSURES, N_SOURCE, SPACING, LUNG_WINDOW, KEEP_IMAGES, get_case, arm_name, save_volume, save_json

torch.set_grad_enabled(False)
d = get_case("cuda"); x = d["image"]; n_z = x.shape[2]
ref = F.interpolate((x + 1024.0).permute(2, 0, 1)[None], size=(512, 512), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) - 1024.0

simulator = StaticCTPoisson(n_source=N_SOURCE, mAs_per_rotation=EXPOSURES)
if RECON == "pls":     # iterative, the study's method: about 5 minutes per exposure on an RTX 4090
    reconstructor = PLSPCG(iters=24, beta=240.1, preconditioner="zernike", n_source=N_SOURCE, inputs_dir="/app/inputs")   # preconditioner files: /app/inputs/zernike_ring240_nx512
else:                  # ramp filtered back projection: seconds per exposure
    reconstructor = RampFBP(n_source=N_SOURCE)
metrics = [RMSE(window_hu=LUNG_WINDOW), PSNR(window_hu=LUNG_WINDOW), SSIM(window_hu=LUNG_WINDOW)]

t0 = time.time(); clean = simulator.expectation(d)       # noise-free line integrals [n_rotation, n_pixel]; the slow part, done once
print(f"forward projection: {clean.shape[0]} rotations x {N_SOURCE} sources x 30 modules x 1,024 pixels in {time.time() - t0:.0f} s")
del x; d["image"] = None; torch.cuda.empty_cache()
reconstructor.prepare(n_z, "cuda")                        # projector, field-of-view mask and preconditioner for this volume

import os, json
results = json.load(open(f"{OUT}/image_quality.json")) if os.path.exists(f"{OUT}/image_quality.json") else {}; sino = {}
for i, mAs in enumerate(EXPOSURES):
    arm = arm_name(mAs)
    if arm in results and results[arm].get("reconstruction") == RECON and os.path.exists(f"{OUT}/{arm}.npy"): print(f"{arm:18s} already reconstructed"); continue      # a re-run continues where it stopped
    y = simulator.sample(d, dose_index=i, seed=_seed(CASE, i), expectation=clean)       # noisy measurement; the seed makes it repeatable
    sino[mAs] = y[clean.shape[0] // 2].reshape(N_SOURCE, 30, 32, 32)[:, :, 16, :].reshape(N_SOURCE, -1).cpu()   # one detector row of the middle rotation
    t0 = time.time(); xh = reconstructor.sample(y); torch.cuda.synchronize(); t = time.time() - t0; del y
    res = dict(mAs_per_rotation=mAs, reconstruction=RECON, photons_per_pixel_in_air=simulator.i0(i), reconstruction_s=round(t, 1))
    for m in metrics: res.update(m.sample(dict(image=xh, reference=ref, spacing_mm=SPACING)))
    save_volume(arm, xh.cpu().numpy()); results[arm] = res; save_json("image_quality.json", results); del xh; torch.cuda.empty_cache()
    print(f"{arm:18s} I0 {res['photons_per_pixel_in_air']:9.0f}  recon {t:4.0f} s  RMSE {res['rmse_hu']:6.1f} HU  PSNR {res['psnr_db']:5.1f} dB  SSIM {res['ssim']:.3f}")
reconstructor.release(); save_json("image_quality.json", results)
if not KEEP_IMAGES: print("wrote", f"{OUT}/image_quality.json"); raise SystemExit

fig, ax = plt.subplots(1, len(EXPOSURES), figsize=(2.6 * len(EXPOSURES), 3.2), squeeze=False)
for a, mAs in zip(ax[0], EXPOSURES):
    if mAs not in sino: a.axis("off"); continue
    a.imshow(sino[mAs].numpy(), cmap="gray", vmin=0, vmax=8, aspect="auto"); a.set_title(f"{mAs:g} mAs per rotation", fontsize=9); a.set_xlabel("detector pixel (30 modules)"); a.set_ylabel("source")
fig.suptitle("Measured line integrals of one rotation (middle detector row)", fontsize=10); fig.tight_layout(); fig.savefig(f"{OUT}/sinogram.png", dpi=130)
print("wrote", OUT)
