"""Step 3 - CT-CLIP (zero-shot finding classification) on the reference image and on every static CT image.

CT-CLIP compares the image with two sentences per finding ("Lung nodule is present." / "Lung nodule is not present.") and returns
P(finding) = softmax of the two similarities.  It answers for the whole volume; it does not say where the nodule is.
Preprocessing inside the wrapper: clip to [-1000, 1000] HU, 0.75 x 0.75 x 1.5 mm, crop / pad to 480 x 480 x 240, divide by 1000.
Output: ctclip.csv (one row per image, 18 findings)
"""
import csv
from ct_laboratory.pipeline import ctclip
from demo_common import OUT, ARMS, SPACING, load_volume

model = ctclip.load_model("cuda:0", "/app/inputs/CT-CLIP_v2.pt")
with open(f"{OUT}/ctclip.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arm"] + ctclip.PATHOLOGIES)
    for arm in ARMS:
        p = ctclip.predict(load_volume(arm), SPACING, model=model)["probabilities"]
        w.writerow([arm] + [f"{p[k]:.4f}" for k in ctclip.PATHOLOGIES]); print(f"{arm:20s} CT-CLIP P(lung nodule) = {p['Lung nodule']:.3f}")
print("wrote", f"{OUT}/ctclip.csv")
