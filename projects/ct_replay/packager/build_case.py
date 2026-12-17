"""Package one simulated patient for the CT replay app.

Reads the precomputed virtual-CT study (reconstructions of every arm, dose, AI readings) and writes a
self-contained folder that the app serves:

    <library>/<SIM-ID>/card.json          what the gallery and the scan screen show
    <library>/<SIM-ID>/thumb.webp         gallery thumbnail
    <library>/<SIM-ID>/stacks/<arm>/<window>/<k>.webp   slice stacks for the comparison view (headline arms)
    <library>/<SIM-ID>/dicom/<series>/*.dcm             every reconstruction as DICOM, imported into the
                                                        app's own Orthanc on first start

Paths to the study live in a private sources.yaml (not in this repository):
    python build_case.py --sources /path/sources.yaml --case <study case id> [--no-dicom] [--no-stacks]
"""
import argparse, csv, glob, json, math, os, re, sys
import numpy as np, torch, yaml
from PIL import Image

WINDOWS = {"lung": (-600.0, 1500.0), "soft": (40.0, 400.0)}          # (level, width) in HU
STUDIES = {"scan": ("SIMULATED static CT chest", "A"), "sweep": ("SIMULATED protocol sweep, analytic FBP", "B"), "methods": ("SIMULATED reconstruction methods", "C")}
FULL_MAS = 14.61                                                         # mAs per rotation = 100 % exposure
METHODS = {"fbp": "Analytic (FBP)", "pls": "Iterative (PLS)", "red": "Deep-learning regularised (RED)", "flower": "Generative (Flow)"}
SHORT = {"fbp": "FBP", "pls": "PLS", "red": "RED", "flower": "FLOW"}


def short_desc(arm, method, mm):
    """DICOM SeriesDescription (64 characters at most): SIM N200 100% FBP 0.75mm"""
    if arm == "reference": return "SIM ORIGINAL CT 2.5mm"
    i = arm_info(arm); e = "NOISEFREE" if i["mAs"] == 0 else f"{i['exposure_pct']:.3g}%"
    return f"SIM N{i['n_source']} {e} {SHORT[method]} {mm}mm"


def sim_id(case):
    n = re.match(r"valid_(\d+)_([a-z])_(\d+)", case)
    return f"SIM-{int(n.group(1)):04d}" + ("" if (n.group(2), n.group(3)) == ("a", "1") else f"{n.group(2).upper()}{n.group(3)}")


def arm_info(arm):
    if arm in ("reference", "ref"):
        return dict(arm="reference", n_source=None, mAs=None, exposure_pct=None, label="Original clinical CT")
    m = re.match(r"N(\d+)_mAs([\d.]+)", arm); n, mas = int(m.group(1)), float(m.group(2))
    pct = 100.0 * mas / FULL_MAS
    exp = "noise-free" if mas == 0 else (f"{pct:.3g}% exposure")
    return dict(arm=arm, n_source=n, mAs=mas, exposure_pct=None if mas == 0 else round(pct, 4), label=f"{n} sources, {exp}")


def window8(sl, win):
    lv, w = WINDOWS[win]; return np.clip((sl - (lv - w / 2)) / w * 255.0, 0, 255).astype(np.uint8)


def jl(path):
    try: return [json.loads(l) for l in open(path)]
    except OSError: return []


def read_csv_row(path, key_col, key):
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r[key_col] == key: return r
    return None


def load_fbp(study, case, arm):
    x = torch.load(f"{study}/sweeps/fbp/{case}/{arm}/fbp.pt", map_location="cpu", weights_only=False)
    return x["hu"].float().numpy(), x


def write_dicom_series(out_dir, vol, origin_xyz, spacing, meta, series_no, desc, uid_seed):
    """vol [x, y, z] in HU, x to patient left, y to posterior, z to superior (DICOM LPS); one file per axial slice."""
    import pydicom
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid, CTImageStorage
    os.makedirs(out_dir, exist_ok=True)
    sk = meta.get("study", "scan"); study_uid = generate_uid(entropy_srcs=[meta["sim_id"], "study", sk]); frame_uid = generate_uid(entropy_srcs=[meta["sim_id"], "frame"])
    series_uid = generate_uid(entropy_srcs=[meta["sim_id"], uid_seed])
    v16 = np.clip(np.round(vol), -1024, 3071).astype(np.int16)
    nx, ny, nz = v16.shape
    for k in range(nz):
        ds = Dataset(); fm = FileMetaDataset()
        sop = generate_uid(entropy_srcs=[meta["sim_id"], uid_seed, str(k)])
        fm.MediaStorageSOPClassUID = CTImageStorage; fm.MediaStorageSOPInstanceUID = sop; fm.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta = fm
        ds.SOPClassUID = CTImageStorage; ds.SOPInstanceUID = sop
        ds.StudyInstanceUID = study_uid; ds.SeriesInstanceUID = series_uid; ds.FrameOfReferenceUID = frame_uid
        ds.PatientName = meta["patient_name"]; ds.PatientID = meta["sim_id"]; ds.PatientSex = meta.get("sex", "O"); ds.PatientAge = meta.get("age", "")
        ds.StudyDescription = STUDIES[sk][0]; ds.SeriesDescription = desc[:64]
        ds.StudyID = meta["sim_id"] + STUDIES[sk][1]; ds.AccessionNumber = meta["sim_id"].replace("-", "") + STUDIES[sk][1]
        ds.StudyDate = ds.SeriesDate = ds.ContentDate = "20261217"; ds.StudyTime = ds.SeriesTime = ds.ContentTime = "120000"
        ds.Modality = "CT"; ds.Manufacturer = "Static CT Simulator"; ds.ManufacturerModelName = "Multi-source static CT (simulated)"
        ds.InstitutionName = "SIMULATION"; ds.BodyPartExamined = "CHEST"; ds.PatientPosition = "HFS"
        ds.SeriesNumber = series_no; ds.InstanceNumber = k + 1; ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.ImagePositionPatient = [float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2] + k * spacing[2])]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.PixelSpacing = [float(spacing[1]), float(spacing[0])]; ds.SliceThickness = float(spacing[2]); ds.SliceLocation = float(origin_xyz[2] + k * spacing[2])
        ds.SamplesPerPixel = 1; ds.PhotometricInterpretation = "MONOCHROME2"; ds.Rows = ny; ds.Columns = nx
        ds.BitsAllocated = 16; ds.BitsStored = 16; ds.HighBit = 15; ds.PixelRepresentation = 1
        ds.RescaleIntercept = 0; ds.RescaleSlope = 1; ds.RescaleType = "HU"
        ds.WindowCenter = [-600, 40]; ds.WindowWidth = [1500, 400]
        if meta.get("ctdivol") is not None: ds.CTDIvol = float(meta["ctdivol"])
        ds.PixelData = np.ascontiguousarray(v16[:, :, k].T).tobytes()
        ds.save_as(os.path.join(out_dir, f"IM{k + 1:04d}.dcm"), enforce_file_format=True)
    return series_uid


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--sources", required=True); ap.add_argument("--case", required=True)
    ap.add_argument("--no-dicom", action="store_true"); ap.add_argument("--no-stacks", action="store_true"); ap.add_argument("--stack-size", type=int, default=512)
    a = ap.parse_args(); C = yaml.safe_load(open(a.sources)); study = C["study"]; case = a.case; sid = sim_id(case)
    out = os.path.join(C["library"], sid); os.makedirs(out, exist_ok=True)
    tech = os.path.isdir(f"{study}/sweeps/recon_v3/results/{case}")
    obs_base = f"{study}/observers/{case}" if os.path.isdir(f"{study}/observers/{case}") else f"{study}/cohort1024/obs/{case}"

    # ---- labels, report, metadata
    lab = read_csv_row(C["labels"], "VolumeName", case + ".nii.gz") or {}
    findings = [k for k, v in lab.items() if k != "VolumeName" and str(v) == "1"]
    rep = read_csv_row(C["reports"], "VolumeName", case + ".nii.gz") or {}
    md = read_csv_row(C["metadata"], "VolumeName", case + ".nii.gz") or {}
    lc = read_csv_row(C["lung_cancer"], "vol", case) or {}
    age = md.get("PatientAge", ""); sex = md.get("PatientSex", "")

    # ---- arms available
    fbp_arms = sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{study}/sweeps/fbp/{case}/N*/fbp.pt"))
    v3_arms = sorted(os.path.basename(p) for p in glob.glob(f"{study}/sweeps/recon_v3/results/{case}/vol/N*")) if tech else []

    # ---- AI readings per arm (all observers found)
    ai = {}
    for f in glob.glob(f"{obs_base}/*/*.jsonl") + glob.glob(f"{obs_base}/*.jsonl"):
        obs = os.path.basename(f)[:-6]
        if obs in ("imgmet",): continue
        for d in jl(f):
            arm = d.get("arm"); r = ai.setdefault(arm, {})
            if "p" in d: r[obs] = {k: round(float(v), 4) for k, v in d["p"].items()}
            elif obs == "sybil": r["sybil"] = [round(float(x), 4) for x in d["risk"]]
            elif obs == "monaidet": r["nodule_detector"] = dict(p=round(float(d["p_nodule"]), 4), boxes=[dict(score=round(float(s), 4), centre_mm=[round(float(c), 1) for c in cc]) for s, cc in zip(d["scores"][:5], d["centre_mm"][:5])])
    am = {}
    try: am = json.load(open(f"{obs_base}/D/arm_metrics.json"))
    except OSError: pass
    lesion = am.get("finding")

    # ---- dose (per 1 mAs per rotation, Monte Carlo)
    dose = None
    try:
        dj = json.load(open(f"{study}/dosimetry/{case}.json"))
        dose = dict(unit="per 1 mAs per rotation", ctdivol_mGy=dj["ctdi"]["ctdi_vol"], dlp_mGycm=dj["dlp"], effective_mSv=dj["effective_dose"], scan_length_cm=dj["scan_length_cm"], n_rotations=dj["n_rot"],
                    organs_mGy={k: round(v["dose"], 4) for k, v in dj["organs"].items()})
    except OSError: pass

    # ---- reference volume on the FBP grid's physical frame
    first = fbp_arms[0] if fbp_arms else None
    vol0, x0 = load_fbp(study, case, "N200_mAs14.61" if "N200_mAs14.61" in fbp_arms else first)
    nx, ny, nz = vol0.shape; dx, dz = x0["dx"], x0["dz"]; ycrop = x0["crop"][1][0]
    full_n = 512
    origin = [-(full_n - 1) / 2 * dx, (ycrop - (full_n - 1) / 2) * dx, 0.0]                 # mm, isocentre at the grid centre
    meta = dict(sim_id=sid, patient_name=f"SIMULATED^{sid}", age=age, sex=sex if sex in ("M", "F") else "O")

    # ---- thumbnail: lesion slice if known, else mid-lung
    k_thumb = int(lesion["ijk"][2]) if lesion else nz * 2 // 3
    th = Image.fromarray(window8(vol0[:, :, k_thumb].T, "lung")).resize((384, int(384 * ny / nx)), Image.LANCZOS); th.save(os.path.join(out, "thumb.webp"), quality=88)

    # ---- slice stacks for headline arms (webp, lung + soft windows)
    head = [x for x in C["headline_arms"] if x in fbp_arms]
    stack_arms = []
    if not a.no_stacks:
        for arm in head:
            vol = vol0 if arm == "N200_mAs14.61" else load_fbp(study, case, arm)[0]
            for win in WINDOWS:
                d = os.path.join(out, "stacks", arm, win); os.makedirs(d, exist_ok=True)
                for k in range(nz):
                    im = Image.fromarray(window8(vol[:, :, k].T, win))
                    if a.stack_size != nx: im = im.resize((a.stack_size, int(round(a.stack_size * ny / nx))), Image.LANCZOS)
                    im.save(os.path.join(d, f"{k:03d}.webp"), quality=85, method=4)
            stack_arms.append(arm)

    # ---- DICOM: every FBP arm at full resolution; every iterative / learned / generative method at 2.5 mm; the reference
    series = []
    if not a.no_dicom:
        sno = 1
        ref = torch.load(f"{study}/sweeps/recon_v3/results/{case}/ref_g.pt", map_location="cpu", weights_only=False) if tech else None
        if ref is not None:
            g = ref["hu"].float().numpy(); gdx = float(ref["dx"]); gn = g.shape[0]
            o = [-(gn - 1) / 2 * gdx, -(gn - 1) / 2 * gdx, 0.0]
            write_dicom_series(os.path.join(out, "dicom", "reference"), g, o, (gdx, gdx, float(ref["dz"])), dict(meta, study="scan"), sno, short_desc("reference", None, 2.5), "reference")
            series.append(dict(key="reference", number=sno, study="scan", description="Original clinical CT (resampled 2.5 mm)")); sno += 1
        order = sorted(fbp_arms, key=lambda s: (-int(re.match(r"N(\d+)", s).group(1)), -float(s.split("mAs")[1])))
        for arm in order:
            ai_ = arm_info(arm); vol = vol0 if arm == "N200_mAs14.61" else load_fbp(study, case, arm)[0]
            desc = f"{ai_['label']}, analytic FBP 0.75 mm"
            write_dicom_series(os.path.join(out, "dicom", f"fbp_{arm}"), vol, origin, (dx, dx, dz), dict(meta, study="scan" if arm in head else "sweep", ctdivol=(dose["ctdivol_mGy"] * ai_["mAs"]) if dose and ai_["mAs"] else None), sno, short_desc(arm, "fbp", 0.75), f"fbp_{arm}")
            series.append(dict(key=f"fbp_{arm}", number=sno, arm=arm, method="fbp", study="scan" if arm in head else "sweep", description=desc)); sno += 1
        for arm in sorted(v3_arms, key=lambda s: (-int(re.match(r"N(\d+)", s).group(1)), -float(s.split("mAs")[1]))):
            for m in ("pls", "red", "flower"):
                f = f"{study}/sweeps/recon_v3/results/{case}/vol/{arm}/{m}.pt"
                if not os.path.exists(f): continue
                g = torch.load(f, map_location="cpu", weights_only=False).float().numpy(); gn = g.shape[0]; gdx = 2.5
                o = [-(gn - 1) / 2 * gdx, -(gn - 1) / 2 * gdx, 0.0]; ai_ = arm_info(arm)
                desc = f"{ai_['label']}, {METHODS[m]} 2.5 mm"
                write_dicom_series(os.path.join(out, "dicom", f"{m}_{arm}"), g, o, (gdx, gdx, 1.5), dict(meta, study="methods", ctdivol=(dose["ctdivol_mGy"] * ai_["mAs"]) if dose and ai_["mAs"] else None), 100 + sno, short_desc(arm, m, 2.5), f"{m}_{arm}")
                series.append(dict(key=f"{m}_{arm}", number=100 + sno, arm=arm, method=m, study="methods", description=desc)); sno += 1

    prev = json.load(open(os.path.join(out, "card.json"))) if os.path.exists(os.path.join(out, "card.json")) else {}
    if a.no_dicom: series = prev.get("series", [])
    stack_arms = [x for x in head if os.path.isdir(os.path.join(out, "stacks", x, "soft"))]
    card = dict(
        sim_id=sid, title=C.get("case_studies", {}).get(case) or (", ".join(findings[:3]) if findings else "No labelled findings"),
        case_study=case in C.get("case_studies", {}), tier="full" if tech else "basic", age=age, sex=sex,
        original_scanner=dict(manufacturer=md.get("Manufacturer"), model=md.get("ManufacturerModelName"), ctdivol_mGy=float(md["CTDIvol"]) if md.get("CTDIvol") else None),
        findings=findings, lung_cancer=str(lc.get("lung_cancer", "0")) == "1",
        report=dict(findings=rep.get("Findings_EN", ""), impression=rep.get("Impressions_EN", "")),
        lesion=None if not lesion else dict(ijk=lesion["ijk"], extent_mm=lesion.get("extent_mm"), volume_mm3=lesion.get("volume_mm3")),
        grid=dict(shape=[nx, ny, nz], dx=dx, dz=dz, origin_mm=origin, stack_size=a.stack_size),
        arms=[arm_info(x) for x in fbp_arms], methods_arms=v3_arms, stack_arms=stack_arms, headline_arms=head,
        dose=dose, ai=ai, series=series, studies={k: dict(description=v[0], uid=__import__("pydicom").uid.generate_uid(entropy_srcs=[sid, "study", k])) for k, v in STUDIES.items() if any(x.get("study") == k for x in series)}, has_mc=len(glob.glob(f"{study}/cohort32/runs/{case}/rot_*.pt")), thumb_slice=k_thumb,
    )
    json.dump(card, open(os.path.join(out, "card.json"), "w"), indent=1)
    print(sid, "arms", len(fbp_arms), "methods", len(v3_arms), "stacks", len(stack_arms), "series", len(series))


if __name__ == "__main__":
    main()
