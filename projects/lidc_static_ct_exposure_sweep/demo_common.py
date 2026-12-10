"""Settings and small helpers shared by the steps.  Change the patient or the exposures with environment variables, e.g.
       EXPOSURES=16,1,0.0625 bash run_lidc.sh LIDC-IDRI-0596
"""
import os, json
import numpy as np

CASE = os.environ.get("CASE", "valid_1001_a_1")              # CT-RATE volume (one ~4 mm lung nodule, no other labelled finding) or an LIDC patient
EXPOSURES = [float(v) for v in os.environ.get("EXPOSURES", "16,4,1,0.25,0.0625,0.015625").split(",")]   # mAs per rotation, high to low
RECON = os.environ.get("RECON", "fbp")                       # reconstruction: "fbp" (ramp filtered back projection, seconds) or "pls" (iterative, minutes)
N_SOURCE = int(os.environ.get("N_SOURCE", "240"))            # x-ray sources on the ring (the stored preconditioner is for 240)
OUT = os.path.join(os.environ.get("WORK", "/work"), CASE)    # everything this demo writes
SPACING = (0.75, 0.75, 1.5)                                  # mm; grid of the reference image and of every reconstruction (512 x 512 x n_z)
LUNG_WINDOW = (-1350.0, 150.0)                               # HU display window, also used for RMSE / PSNR / SSIM
KEEP_IMAGES = os.environ.get("KEEP_IMAGES", "1") == "1"      # 0: no pictures are written (run_lidc.sh also deletes the volumes at the end)

os.makedirs(OUT, exist_ok=True)


def get_case(device="cuda"):
    """The image dataset is chosen by the case name: "LIDC-IDRI-0596" -> LIDC (with radiologist ground truth), "valid_..." -> CT-RATE.
    -> dict(image [X, Y, Z] HU on a 384 mm square at 1.5 mm slices, spacing_mm, labels, and for LIDC: nodules, native)"""
    if CASE.startswith("LIDC"):
        from ct_laboratory.pipeline.lidc import LIDC
        d = LIDC().get(CASE, device=device); d["monai_detector_split"] = detector_split(CASE)
        return d
    from ct_laboratory.pipeline.image_datasets import CTRate
    return CTRate(split="valid", fov_mm=384, slice_mm=1.5, local_root="/data/ct-rate/hf").get(CASE, device=device)


def detector_split(case, table=os.path.join(os.path.dirname(os.path.abspath(__file__)), "lidc_monai_detector_split.csv")):
    """Was this patient used to train the MONAI nodule detector?  -> "training", "validation" or "not in the list".

    The detector (MONAI bundle lung_nodule_ct_detection) was trained on LUNA16, which is 888 of the LIDC-IDRI scans, with the split file
    dataset_fold0.json of the bundle: 534 scans for training, 67 for validation (the 601 LUNA16 scans that have a nodule marked by >= 3 readers).
    "not in the list" = the model never saw the scan, but LUNA16 holds no confirmed nodule for it (or the scan is not in LUNA16).
    Only "validation" patients give a fair test of this detector; they are listed in lidc_validation_cases.txt."""
    import csv
    s = {r["monai_detector_fold0"] for r in csv.DictReader(open(table)) if r["patient"] == case}
    return "training" if "training" in s else "validation" if "validation" in s else "not in the list"


def arm_name(mAs):
    return f"static_mAs{mAs:g}"


ARMS = ["reference"] + [arm_name(m) for m in EXPOSURES]      # "reference" = the original rotating CT image


def save_volume(arm, hu):
    """HU volume [X, Y, Z] -> <OUT>/<arm>.npy.  The reference is kept as float32; reconstructions as 16-bit HU, like a DICOM export."""
    hu = np.asarray(hu, dtype=np.float32)
    np.save(os.path.join(OUT, arm + ".npy"), hu if arm == "reference" else np.clip(np.round(hu), -32768, 32767).astype(np.int16))


def load_volume(arm):
    """<OUT>/<arm>.npy -> float32 HU volume [X, Y, Z].  Array order is that of the CT-RATE NIfTI file (LPS: x to patient left, y to posterior, z up)."""
    return np.load(os.path.join(OUT, arm + ".npy")).astype(np.float32)


def save_json(name, obj):
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def load_json(name):
    with open(os.path.join(OUT, name)) as f:
        return json.load(f)
