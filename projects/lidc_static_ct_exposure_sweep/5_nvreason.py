"""Step 5 - NV-Reason-CT (NVIDIA 3D vision-language model) on the reference image and on every static CT image.

Two ways of asking:
  score    "Lung nodule: present or absent in this CT? Answer Yes (for present) or No (for absent)."  ->  P(Yes) from the first answer token
           (done for all 18 CT-RATE findings; this is the number used for AUC)
  report   "Write a structured chest CT report."  ->  free text; written for the images listed in REPORT_ARMS
The model reads a 192^3 chest crop at 2 mm voxels, so a 4 mm nodule is about two voxels wide for it.
Output: nvreason.csv (one row per image, 18 findings), nvreason_reports.json
"""
import os, sys, csv, time
from ct_laboratory.pipeline.observers import nv_reason_ct as nvreason_obs     # puts /cache/deps/nvreason (transformers 5.6) first on the path
from demo_common import OUT, ARMS, SPACING, load_volume, save_json

REPORT_ARMS = [a for a in os.environ.get("REPORT_ARMS", f"reference,static_mAs1,{ARMS[-1]}").split(",") if a in ARMS]
model = nvreason_obs.NVReasonObserver("cuda:0"); reports = {}
with open(f"{OUT}/nvreason.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["arm"] + nvreason_obs.PATHOLOGIES)
    for arm in ARMS:
        hu = load_volume(arm); t0 = time.time(); p = model.predict(hu, SPACING)
        w.writerow([arm] + [f"{p[k]:.4f}" for k in nvreason_obs.PATHOLOGIES]); f.flush()
        print(f"{arm:20s} NV-Reason-CT P(lung nodule) = {p['Lung nodule']:.3f}   ({time.time() - t0:.0f} s)", flush=True)
        if arm in REPORT_ARMS:
            t0 = time.time(); reports[arm] = nvreason_obs.write_report(model, hu, SPACING); print(f"{'':20s} report written ({time.time() - t0:.0f} s)", flush=True)
save_json("nvreason_reports.json", reports)
for arm, r in reports.items(): print(f"\n----- report: {arm} -----\n{r}")
print("wrote", f"{OUT}/nvreason.csv, nvreason_reports.json")
