"""Step 4 - MONAI lung nodule detector (RetinaNet 3D trained on LUNA16) on the reference image and on every static CT image.

Unlike CT-CLIP this model localises: it returns boxes (centre, size in mm) with a score each.  Two numbers are kept per image:
  p_nodule   the highest box score (a patient-level "is there a nodule" score)
  matched    for each box found on the reference image with score >= 0.3, the score of the box at the same place (within 5 mm) in this image
Output: monai_detector.json (boxes with score >= 0.05 per image), monai_detector.csv
"""
import sys, csv
import numpy as np
from ct_laboratory.pipeline.observers import monai_detector as monaidet_obs
from demo_common import OUT, ARMS, SPACING, load_volume, save_json

model = monaidet_obs.MonaiDetObserver("cuda:0")
boxes = {}
for arm in ARMS:
    o = model.predict(load_volume(arm), SPACING); k = [j for j, s in enumerate(o["scores"]) if s >= 0.05]
    boxes[arm] = dict(p_nodule=o["p_nodule"], scores=[o["scores"][j] for j in k], centre_mm=[o["centre_mm"][j] for j in k], size_mm=[o["size_mm"][j] for j in k])

ref = boxes["reference"]; targets = [j for j, s in enumerate(ref["scores"]) if s >= 0.3]      # the nodules "known" from the original image
with open(f"{OUT}/monai_detector.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arm", "p_nodule", "n_boxes_score_0.5"] + [f"reference_box{j + 1}_score" for j in targets])
    for arm in ARMS:
        b = boxes[arm]; c = np.array(b["centre_mm"]).reshape(-1, 3); matched = []
        for j in targets:
            dist = np.linalg.norm(c - np.array(ref["centre_mm"][j]), axis=1) if len(c) else np.array([])
            matched.append(max([b["scores"][i] for i in np.where(dist < 5.0)[0]], default=0.0))       # 0 = no box there any more
        b["matched_reference_boxes"] = matched
        w.writerow([arm, f"{b['p_nodule']:.4f}", sum(s >= 0.5 for s in b["scores"])] + [f"{m:.4f}" for m in matched])
        print(f"{arm:20s} highest box score {b['p_nodule']:.3f}   boxes >= 0.5: {sum(s >= 0.5 for s in b['scores'])}   reference boxes re-found: " + ", ".join(f"{m:.2f}" for m in matched))
save_json("monai_detector.json", boxes); print("wrote", f"{OUT}/monai_detector.csv, monai_detector.json")
