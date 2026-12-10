"""Step 7 (LIDC only) - score everything against the radiologists' ground truth and write one metrics file.

Per image (original rotating CT and every static CT exposure):
  image quality        RMSE, PSNR, SSIM of the whole volume (from step 2)
  patient level        CT-CLIP P(lung nodule), NV-Reason-CT P(lung nodule), MONAI highest box score
  per ground-truth nodule
      detector_score   highest score of a MONAI box whose centre lies inside the nodule (within its radius, at least 3 mm); 0 = missed
      detected         detector_score >= 0.5
      local_rmse_hu    RMSE against the original image in a cube of 2 x diameter (at least 20 mm) around the nodule
      contrast_hu      mean HU of the nodule core (radius = diameter / 4) minus mean HU of the shell 1 to 1.5 diameters from the centre
      cnr              contrast / noise, noise = standard deviation of (image - original) in that cube
  false_positives      MONAI boxes with score >= 0.5 that hit no ground-truth nodule (of any reader count)
  sensitivity          detected / all, over nodules marked by at least 3 of the 4 readers
Output: metrics.json (everything), metrics_nodules.csv (one row per image and nodule), metrics_images.csv (one row per image)
"""
import csv
import numpy as np
from demo_common import CASE, OUT, ARMS, EXPOSURES, N_SOURCE, SPACING, load_volume, load_json, save_json

pre = load_json("preprocess.json"); gt = pre["nodules"]; assert gt is not None, "this step needs an LIDC case"
iq = load_json("image_quality.json"); det = load_json("monai_detector.json")
rows = lambda name: {r["arm"]: r for r in csv.DictReader(open(f"{OUT}/{name}"))}
clip, nv = rows("ctclip.csv"), rows("nvreason.csv"); sp = np.array(SPACING)
ref = load_volume("reference"); shape = np.array(ref.shape); extent = (shape - 1) * sp


def region(q):
    """Index window and distance map (mm) of the cube around nodule q."""
    c = np.array(q["centre_vox"]); half = max(q["diameter_mm"], 10.0)
    lo = np.maximum(np.floor(c - half / sp).astype(int), 0); hi = np.minimum(np.ceil(c + half / sp).astype(int) + 1, shape)
    g = np.meshgrid(*[np.arange(lo[i], hi[i]) for i in range(3)], indexing="ij")
    return tuple(slice(lo[i], hi[i]) for i in range(3)), np.sqrt(sum(((g[i] - c[i]) * sp[i]) ** 2 for i in range(3)))


arms = {}
for arm in ARMS:
    x = ref if arm == "reference" else load_volume(arm); b = det[arm]
    c = np.array(b["centre_mm"]).reshape(-1, 3); c[:, :2] = extent[:2] - c[:, :2]          # detector boxes are RAS mm; flip x, y to array (LPS) mm
    s = np.array(b["scores"]); hit_any = np.zeros(len(s), bool); nods = []
    for q in gt:
        d = np.linalg.norm(c - np.array(q["centre_mm"]), axis=1) if len(s) else np.array([]); hit = d < max(q["diameter_mm"] / 2, 3.0); hit_any |= hit
        w, r = region(q); core = x[w][r <= q["diameter_mm"] / 4]; shell = x[w][(r >= q["diameter_mm"]) & (r <= 1.5 * q["diameter_mm"])]
        contrast = float(core.mean() - shell.mean()); err = x[w] - ref[w]
        nods.append(dict(detector_score=float(s[hit].max()) if hit.any() else 0.0, detected=bool(hit.any() and s[hit].max() >= 0.5),
                         local_rmse_hu=float(np.sqrt((err ** 2).mean())), contrast_hu=contrast, cnr=float(contrast / err.std()) if arm != "reference" else None))
    sure = [n for n, q in zip(nods, gt) if q["n_readers"] >= 3]
    arms[arm] = dict(**iq.get(arm, {}), ctclip_p_lung_nodule=float(clip[arm]["Lung nodule"]), nvreason_p_lung_nodule=float(nv[arm]["Lung nodule"]),
                     monai_highest_box_score=b["p_nodule"], false_positives=int(((s >= 0.5) & ~hit_any).sum()),
                     sensitivity=(sum(n["detected"] for n in sure) / len(sure)) if sure else None, nodules=nods)

save_json("metrics.json", dict(case=CASE, dataset="LIDC-IDRI", n_source=N_SOURCE, exposures_mAs_per_rotation=EXPOSURES, grid_spacing_mm=list(SPACING),
                               native=pre["native"], monai_detector_split=pre.get("monai_detector_split"), ground_truth_nodules=gt, arms=arms))
with open(f"{OUT}/metrics_images.csv", "w", newline="") as f:
    k = ["mAs_per_rotation", "rmse_hu", "psnr_db", "ssim", "ctclip_p_lung_nodule", "nvreason_p_lung_nodule", "monai_highest_box_score", "sensitivity", "false_positives"]
    w = csv.writer(f); w.writerow(["case", "monai_detector_split", "image"] + k)
    for arm, a in arms.items(): w.writerow([CASE, pre.get("monai_detector_split"), arm] + [("" if a.get(j) is None else f"{a[j]:.4g}") for j in k])
with open(f"{OUT}/metrics_nodules.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["case", "monai_detector_split", "image", "mAs_per_rotation", "nodule", "diameter_mm", "n_readers", "malignancy", "subtlety", "texture", "detector_score", "detected", "local_rmse_hu", "contrast_hu", "cnr"])
    for arm, a in arms.items():
        for j, (q, n) in enumerate(zip(gt, a["nodules"])):
            w.writerow([CASE, pre.get("monai_detector_split"), arm, a.get("mAs_per_rotation", ""), j + 1, f"{q['diameter_mm']:.1f}", q["n_readers"], q["malignancy"], q["subtlety"], q["texture"],
                        f"{n['detector_score']:.4f}", int(n["detected"]), f"{n['local_rmse_hu']:.1f}", f"{n['contrast_hu']:.1f}", "" if n["cnr"] is None else f"{n['cnr']:.2f}"])

print(f"{CASE}: {len(gt)} ground-truth nodules: " + "; ".join(f"#{j + 1} {q['diameter_mm']:.0f} mm, {q['n_readers']} readers, malignancy {q['malignancy']:.0f}" for j, q in enumerate(gt)))
print(f"{'image':18s} {'RMSE':>6s} {'SSIM':>6s} {'CT-CLIP':>8s} {'NV-Reason':>9s} {'FP':>3s}  detector score (contrast / noise) per nodule")
for arm, a in arms.items():
    print(f"{arm:18s} {a.get('rmse_hu', 0):6.1f} {a.get('ssim', 1):6.3f} {a['ctclip_p_lung_nodule']:8.3f} {a['nvreason_p_lung_nodule']:9.3f} {a['false_positives']:3d}  "
          + "  ".join(f"{n['detector_score']:.2f}" + ("" if n["cnr"] is None else f" ({n['cnr']:.1f})") for n in a["nodules"]))
print("wrote", f"{OUT}/metrics.json, metrics_images.csv, metrics_nodules.csv")
