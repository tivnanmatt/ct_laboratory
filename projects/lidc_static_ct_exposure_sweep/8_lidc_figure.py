"""Step 8 (LIDC only) - one picture of the result: radiologists' outlines, the original image, and the static CT exposure sweep.

Columns   1  original rotating CT with the readers' outlines of the nodule (one colour per reader)
          2  original rotating CT, no overlay
          3+ static CT at each exposure, high to low
Rows      axial slice through the nodule centre (lung window, box = magnified region); 60 mm magnified view; metrics of that image
Set NODULE=2 for the second ground-truth nodule (they are numbered as in metrics_nodules.csv).
Output: lidc_summary.png
"""
import os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from demo_common import CASE, OUT, RECON, ARMS, EXPOSURES, SPACING, LUNG_WINDOW, load_volume, load_json

ORIGINAL, STATIC, ROI, DETECTOR = "#59606A", "#AA44FF", "#FFDB6D", "#52DAF2"
READERS = ["#FFDB6D", "#52DAF2", "#FF8A5C", "#9BE08A"]                      # one colour per radiologist
M = load_json("metrics.json"); gt = M["ground_truth_nodules"]; j = int(os.environ.get("NODULE", "1")) - 1; q = gt[j]
det = load_json("monai_detector.json"); nx = ny = 512; extent = (nx - 1) * SPACING[0]
cx, cy, cz = q["centre_vox"]; k = int(round(cz)); hw = 30 / SPACING[0]; lo, hi = LUNG_WINDOW
cols = [("reference", True)] + [(a, False) for a in ARMS]; n = len(cols)
fig = plt.figure(figsize=(1.8 * n, 5.35)); gs = fig.add_gridspec(3, n, height_ratios=[1, 1, 0.72], hspace=0.06, wspace=0.04, left=0.125, right=0.995, top=0.855, bottom=0.0)
for c, (arm, overlay) in enumerate(cols):
    sl = load_volume(arm)[:, :, k].T; a = M["arms"][arm]; nod = a["nodules"][j]; orig = arm == "reference"
    title = ("Original rotating CT\nradiologists' outlines" if overlay else "Original rotating CT\nno overlay") if orig else f"Static CT\n{EXPOSURES[c - 2]:.3g} mAs per rotation"
    ax = fig.add_subplot(gs[0, c]); ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi); ax.add_patch(Rectangle((cx - hw, cy - hw), 2 * hw, 2 * hw, fill=False, ec=ROI, lw=0.8)); ax.axis("off")
    ax.set_title(title, fontsize=7.5, color="white", pad=7, linespacing=1.3, bbox=dict(boxstyle="square,pad=0.35", fc=ORIGINAL if orig else STATIC, ec="none"))
    ax = fig.add_subplot(gs[1, c]); ax.imshow(sl, cmap="gray", vmin=lo, vmax=hi); ax.set_xlim(cx - hw, cx + hw); ax.set_ylim(cy + hw, cy - hw); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(ROI)
    if overlay:
        for r in sorted({o["reader"] for o in q["contours"]}):
            mine = [o for o in q["contours"] if o["reader"] == r]; o = min(mine, key=lambda t: abs(t["z_vox"] - k))      # this reader's outline on the nearest slice
            if abs(o["z_vox"] - k) <= 1.0:
                p = np.array(o["xy_vox"] + o["xy_vox"][:1]); ax.plot(p[:, 0], p[:, 1], color=READERS[r % 4], lw=1.0)
    elif not orig:                                                                                                       # the detector's box at the nodule, if it found one
        b = det[arm]; cen = np.array(b["centre_mm"]).reshape(-1, 3); cen[:, :2] = extent - cen[:, :2]
        d = np.linalg.norm(cen - np.array(q["centre_mm"]), axis=1) if len(cen) else np.array([]); hit = np.where(d < max(q["diameter_mm"] / 2, 3.0))[0]
        if len(hit):
            t = max(hit, key=lambda u: b["scores"][u]); w, h, _ = b["size_mm"][t]
            ax.add_patch(Rectangle((cen[t, 0] / SPACING[0] - w / SPACING[0] / 2 - 3, cen[t, 1] / SPACING[1] - h / SPACING[1] / 2 - 3), w / SPACING[0] + 6, h / SPACING[1] + 6, fill=False, ec=DETECTOR, lw=1.0, ls="--"))
    ax = fig.add_subplot(gs[2, c]); ax.axis("off")
    if overlay:
        txt = f"Ground truth:\n{q['diameter_mm']:.0f} mm nodule\n{q['n_readers']} of 4 readers\nmalignancy {q['malignancy']:.0f} of 5\nsubtlety {q['subtlety']:.0f} of 5"
    else:
        txt = "\n".join([f"{a['rmse_hu']:.0f}" if not orig else "–", f"{a['ssim']:.2f}" if not orig else "–", f"{a['ctclip_p_lung_nodule']:.2f}", f"{a['nvreason_p_lung_nodule']:.2f}",
                         f"{nod['detector_score']:.2f}", f"{a['false_positives']}"])
    ax.text(0.5, 0.95, txt, ha="center", va="top", fontsize=8, linespacing=1.45, transform=ax.transAxes, color=ORIGINAL if overlay else "black", style="italic" if overlay else "normal")
    if c == 0:
        ax.text(-0.08, 0.95, "RMSE (HU)\nSSIM\nCT-CLIP P(nodule)\nNV-Reason-CT P(nodule)\nMONAI score at nodule\nMONAI false boxes", ha="right", va="top", fontsize=8, linespacing=1.45, transform=ax.transAxes, color=ORIGINAL, fontweight="bold")
fig.suptitle(f"{CASE}, nodule {j + 1}: simulated static CT exposure sweep ({'ramp FBP' if RECON == 'fbp' else 'penalised least squares'} reconstruction), 240 sources.  "
             f"Dashed box: MONAI detection at the nodule.  Patient is in the detector's {M.get('monai_detector_split')} set.", fontsize=8.5, y=0.99)
fig.savefig(f"{OUT}/lidc_summary.png", dpi=180); print("wrote", f"{OUT}/lidc_summary.png")
