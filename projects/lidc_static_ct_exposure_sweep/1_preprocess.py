"""Step 1 - preprocessing: one CT-RATE volume or LIDC patient -> the reference image on the reconstruction grid.

What happens to the original rotating CT image:
  1. read the image in HU (CT-RATE: NIfTI, `valid_fixed` values are already HU, do not apply the slope / intercept of the metadata CSV;
     LIDC: DICOM slices sorted feet to head, slope / intercept applied, plus the radiologists' nodule outlines from the XML file, see ct_laboratory/pipeline/lidc.py)
  2. resample along z to 1.5 mm slices; 1024 x 1024 matrices are 2 x 2 averaged
  3. centre-crop / pad (-1024 HU) to a 384 mm square, so the patient lies inside the simulated scanner's field of view
  4. resample in-plane to 512 x 512 (0.75 mm): this is the grid of every reconstruction, so images can be compared voxel by voxel
Output: reference.npy, preprocess.json (labels, shapes, LIDC ground-truth nodules on this grid), preprocess.png
"""
import torch, torch.nn.functional as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from demo_common import CASE, OUT, SPACING, LUNG_WINDOW, KEEP_IMAGES, get_case, save_volume, save_json

d = get_case("cuda")                                    # steps 1-3: dict(image [X, Y, Z] HU, spacing_mm, labels, ...)
if CASE.startswith("LIDC"):
    nat = d["native"]; print(f"{CASE}: {nat['shape'][1]} x {nat['shape'][0]} x {nat['shape'][2]} voxels, pixel {nat['pixel_mm']:.3f} mm, slice {nat['slice_mm']:.2f} mm, {nat['kvp']:.0f} kVp, {nat['manufacturer']} {nat['kernel']}")
else:
    import nibabel as nib; p = CASE.split("_"); h = nib.load(f"/data/ct-rate/hf/dataset/valid_fixed/{p[0]}_{p[1]}/{p[0]}_{p[1]}_{p[2]}/{CASE}.nii.gz")
    nat = dict(shape=list(h.shape), spacing_mm=[float(v) for v in h.header.get_zooms()[:3]]); print(f"{CASE}: file {h.shape} voxels, spacing {[round(v, 3) for v in nat['spacing_mm']]} mm")
x = d["image"]; print(f"after crop to 384 mm and 1.5 mm slices: {tuple(x.shape)}, spacing {[round(v, 3) for v in d['spacing_mm']]} mm")
ref = F.interpolate((x + 1024.0).permute(2, 0, 1)[None], size=(512, 512), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) - 1024.0   # step 4
print(f"reference image: {tuple(ref.shape)}, spacing {SPACING} mm")
findings = [k for k, v in d["labels"].items() if v]; print("findings (labels):", findings or "none")
if "monai_detector_split" in d:
    print(f"MONAI detector: this patient is in its {d['monai_detector_split']} set" if d["monai_detector_split"] != "not in the list" else "MONAI detector: this patient was not used for it")
    if d["monai_detector_split"] == "training": print("  WARNING: the detector was trained on this patient; its scores here are not a fair test")
for q in d.get("nodules", []):
    print(f"  ground-truth nodule: {q['diameter_mm']:4.1f} mm, marked by {q['n_readers']} of 4 readers, malignancy {q['malignancy']:.0f}/5, subtlety {q['subtlety']:.0f}/5, voxel {[round(v) for v in q['centre_vox']]}")

save_volume("reference", ref.cpu().numpy())
save_json("preprocess.json", dict(case=CASE, native=nat, shape=list(ref.shape), spacing_mm=list(SPACING), labels=d["labels"], nodules=d.get("nodules"), monai_detector_split=d.get("monai_detector_split")))
if not KEEP_IMAGES: print("wrote", f"{OUT}/preprocess.json"); raise SystemExit

r = ref.cpu().numpy(); nx, ny, nz = r.shape; lo, hi = LUNG_WINDOW
fig, ax = plt.subplots(1, 3, figsize=(10, 3.6), facecolor="black")
ax[0].imshow(r[:, :, nz // 2].T, cmap="gray", vmin=lo, vmax=hi); ax[0].set_title("axial", color="w")
ax[1].imshow(r[:, ny // 2, ::-1].T, cmap="gray", vmin=lo, vmax=hi, aspect=SPACING[2] / SPACING[0]); ax[1].set_title("coronal", color="w")
ax[2].imshow(r[nx // 2, :, ::-1].T, cmap="gray", vmin=lo, vmax=hi, aspect=SPACING[2] / SPACING[1]); ax[2].set_title("sagittal", color="w")
for a in ax: a.axis("off")
fig.suptitle(f"{CASE}: original rotating CT on the reconstruction grid (lung window)", color="w", fontsize=10)
fig.savefig(f"{OUT}/preprocess.png", dpi=150, bbox_inches="tight", facecolor="black"); print("wrote", f"{OUT}/reference.npy, preprocess.png")
