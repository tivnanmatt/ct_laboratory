"""Step 6 - one summary figure: the nodule at every exposure, and what each AI model says about it.

Row 1  axial slice through the nodule the MONAI detector found on the original image (lung window), box = magnified region
Row 2  60 mm magnified view; the detector's box at that place and its score ("no box" = not found there)
Row 3  lung nodule score of the three models, and image quality, against exposure
Output: summary.png, summary.csv
"""
import csv
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from demo_common import CASE, OUT, ARMS, EXPOSURES, SPACING, LUNG_WINDOW, arm_name, load_volume, load_json

ORIGINAL, STATIC, ROI = "#59606A", "#AA44FF", "#FFDB6D"                          # original rotating CT, static CT, magnified region
MODELS = {"CT-CLIP": "#2F81E6", "MONAI detector": "#009CA6", "NV-Reason-CT": "#33279B"}
rows = lambda name: {r["arm"]: r for r in csv.DictReader(open(f"{OUT}/{name}"))}
clip, nv, det = rows("ctclip.csv"), rows("nvreason.csv"), load_json("monai_detector.json"); iq = load_json("image_quality.json")
score = {"CT-CLIP": {a: float(clip[a]["Lung nodule"]) for a in ARMS}, "NV-Reason-CT": {a: float(nv[a]["Lung nodule"]) for a in ARMS},
         "MONAI detector": {a: det[a]["p_nodule"] for a in ARMS}}

ref = det["reference"]; assert ref["scores"], "the detector found no box on the reference image: choose another CASE"
cx, cy, cz = ref["centre_mm"][0]                                                  # detector coordinates are RAS mm; the arrays are LPS, so x and y are flipped
nx, ny = 512, 512; i0, j0, k0 = nx - 1 - cx / SPACING[0], ny - 1 - cy / SPACING[1], int(round(cz / SPACING[2])); hw = 30 / SPACING[0]
lo, hi = LUNG_WINDOW; n = len(ARMS)
fig = plt.figure(figsize=(1.75 * n, 7.6)); gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 1.15], hspace=0.16, wspace=0.04, left=0.05, right=0.99, top=0.93, bottom=0.08)
for c, arm in enumerate(ARMS):
    sl = load_volume(arm)[:, :, k0].T; col = ORIGINAL if arm == "reference" else STATIC
    title = "Original rotating CT" if arm == "reference" else f"Static CT\n{EXPOSURES[c - 1]:g} mAs per rotation"
    a = fig.add_subplot(gs[0, c]); a.imshow(sl, cmap="gray", vmin=lo, vmax=hi); a.add_patch(Rectangle((i0 - hw, j0 - hw), 2 * hw, 2 * hw, fill=False, ec=ROI, lw=0.9))
    a.set_title(title, fontsize=8, color="white", backgroundcolor=col, pad=4); a.axis("off")
    a = fig.add_subplot(gs[1, c]); a.imshow(sl, cmap="gray", vmin=lo, vmax=hi); a.set_xlim(i0 - hw, i0 + hw); a.set_ylim(j0 + hw, j0 - hw); a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values(): s.set_color(ROI)
    b = det[arm]; d = [np.linalg.norm(np.array(q) - np.array([cx, cy, cz])) for q in b["centre_mm"]]; hit = [q for q in range(len(d)) if d[q] < 5.0]
    if hit:
        q = max(hit, key=lambda t: b["scores"][t]); w, h, _ = b["size_mm"][q]; bi, bj = nx - 1 - b["centre_mm"][q][0] / SPACING[0], ny - 1 - b["centre_mm"][q][1] / SPACING[1]
        a.add_patch(Rectangle((bi - w / SPACING[0] / 2 - 4, bj - h / SPACING[1] / 2 - 4), w / SPACING[0] + 8, h / SPACING[1] + 8, fill=False, ec=MODELS["MONAI detector"], lw=1.2))
        a.set_xlabel(f"detector box: {b['scores'][q]:.2f}", fontsize=8, color=MODELS["MONAI detector"])
    else: a.set_xlabel("detector: no box", fontsize=8, color=ORIGINAL)

x = np.array(EXPOSURES); arms = [arm_name(m) for m in EXPOSURES]
a = fig.add_subplot(gs[2, : n // 2])
for m, col in MODELS.items():
    a.plot(x, [score[m][k] for k in arms], "o-", color=col, lw=1.4, ms=4, label=m); a.axhline(score[m]["reference"], color=col, lw=0.9, ls=":")
a.set_xscale("log", base=2); a.invert_xaxis(); a.set_xticks(x); a.set_xticklabels([f"{v:g}" for v in x], fontsize=7); a.set_ylim(-0.04, 1.04)
a.set_xlabel("Exposure (mAs per rotation)", fontsize=8); a.set_ylabel("Lung nodule score", fontsize=8); a.tick_params(labelsize=7)
a.set_title("Lung nodule score of each AI model (dotted: on original rotating CT)", fontsize=8, loc="left"); a.legend(fontsize=7, frameon=False, loc="center left")
a = fig.add_subplot(gs[2, n // 2 + 1:]); a.plot(x, [iq[k]["rmse_hu"] for k in arms], "o-", color=STATIC, lw=1.4, ms=4)
a.set_xscale("log", base=2); a.invert_xaxis(); a.set_xticks(x); a.set_xticklabels([f"{v:g}" for v in x], fontsize=7); a.set_xlabel("Exposure (mAs per rotation)", fontsize=8)
a.set_ylabel("RMSE (HU)", fontsize=8, color=STATIC); a.tick_params(labelsize=7); a2 = a.twinx(); a2.plot(x, [iq[k]["ssim"] for k in arms], "s--", color=ORIGINAL, lw=1.2, ms=4)
a2.set_ylabel("SSIM", fontsize=8, color=ORIGINAL); a2.tick_params(labelsize=7); a2.set_ylim(0, 1); a.set_title("Image quality against the original image", fontsize=8, loc="left")
for s in ("top",): a.spines[s].set_visible(False); a2.spines[s].set_visible(False)
fig.suptitle(f"{CASE}: one patient, simulated static CT exposure sweep, three AI models for lung nodules", fontsize=10)
fig.savefig(f"{OUT}/summary.png", dpi=170)

with open(f"{OUT}/summary.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["image", "mAs_per_rotation", "rmse_hu", "psnr_db", "ssim", "ctclip_p_lung_nodule", "monai_highest_box_score", "monai_score_at_reference_nodule", "nvreason_p_lung_nodule"])
    for arm in ARMS:
        q = iq.get(arm, {}); w.writerow([arm, q.get("mAs_per_rotation", ""), *(f"{q[k]:.3f}" if k in q else "" for k in ("rmse_hu", "psnr_db", "ssim")),
                                         f"{score['CT-CLIP'][arm]:.3f}", f"{score['MONAI detector'][arm]:.3f}", f"{det[arm]['matched_reference_boxes'][0]:.3f}", f"{score['NV-Reason-CT'][arm]:.3f}"])
print(open(f"{OUT}/summary.csv").read()); print("wrote", f"{OUT}/summary.png, summary.csv")
