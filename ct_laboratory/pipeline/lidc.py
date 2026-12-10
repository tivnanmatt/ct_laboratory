"""LIDC-IDRI as an image dataset with ground truth: `LIDC().get(case)` returns the image and the radiologists' nodules.
Used by projects/lidc_static_ct_exposure_sweep.

LIDC-IDRI (TCIA): 1,010 patients, chest CT read by up to four thoracic radiologists.  Each reader outlined every nodule >= 3 mm
slice by slice and rated it (subtlety, malignancy 1-5, texture, ...).  The annotations are the XML file next to the DICOM slices.

Here the outlines of different readers that overlap are merged into one nodule:
    centre (mean of the readers' outline centres), diameter (mean of the readers' largest in-plane extent),
    n_readers (how many of the four marked it: a measure of how certain the nodule is), median malignancy / subtlety / texture,
    contours (every reader's outline on every slice, in reference voxel coordinates).
The image gets the same preprocessing as image_datasets.CTRate (1.5 mm slices, 384 mm square crop),
and the nodule centres are moved with it, so `centre_vox` indexes the 512 x 512 x n reference image and every reconstruction.
"""
import os, glob
import xml.etree.ElementTree as ET
import numpy as np, torch, torch.nn.functional as F

NS = "{http://www.nih.gov}"
ROOT = os.environ.get("LIDC_ROOT", "/data/LIDC/LIDC-IDRI")      # <root>/<patient>/<study>/<series>/*.dcm + *.xml, as downloaded from TCIA
RATINGS = ("subtlety", "malignancy", "texture", "calcification", "spiculation")


def find_series(case, root=ROOT):
    """Folder of the CT series of a patient ("LIDC-IDRI-0003"): the one with the annotation XML and the most slices."""
    best = None
    for x in glob.glob(os.path.join(root, case, "*", "*", "*.xml")):
        n = len(glob.glob(os.path.join(os.path.dirname(x), "*.dcm")))
        if best is None or n > best[0]: best = (n, os.path.dirname(x), x)
    if best is None or best[0] < 20: raise FileNotFoundError(f"no annotated CT series for {case}")
    return best[1], best[2]


def read_annotations(xml_path):
    """-> one dict per (reader, nodule >= 3 mm): points [[x_px, y_px, z_mm], ...] of the outlines, and the reader's ratings."""
    out = []
    for r, session in enumerate(ET.parse(xml_path).getroot().iter(NS + "readingSession")):
        for nod in session.iter(NS + "unblindedReadNodule"):
            ch = nod.find(NS + "characteristics"); pts = []; outlines = []
            for roi in nod.iter(NS + "roi"):
                if (roi.findtext(NS + "inclusion") or "TRUE").strip().upper() != "TRUE": continue        # holes are skipped
                z = float(roi.findtext(NS + "imageZposition"))
                xy = [[float(e.findtext(NS + "xCoord")), float(e.findtext(NS + "yCoord"))] for e in roi.iter(NS + "edgeMap")]
                pts += [[x, y, z] for x, y in xy]; outlines.append((z, xy))
            if ch is None or ch.findtext(NS + "malignancy") is None or len(pts) < 3: continue           # nodules < 3 mm are a single point with no ratings
            out.append(dict(reader=r, points=np.array(pts), outlines=outlines, **{k: int(ch.findtext(NS + k) or 0) for k in RATINGS}))
    return out


def merge_readers(ann, pixel_mm):
    """Group the readers' outlines into nodules: two outlines are the same nodule when their centres are closer than the larger radius."""
    for a in ann:
        p = a["points"]; a["centre"] = np.array([p[:, 0].mean() * pixel_mm, p[:, 1].mean() * pixel_mm, p[:, 2].mean()])     # mm (z in scanner coordinates)
        a["diameter"] = max(np.ptp(p[:, 0]), np.ptp(p[:, 1])) * pixel_mm + pixel_mm
    groups = []
    for a in sorted(ann, key=lambda q: -q["diameter"]):
        for g in groups:
            c = np.mean([q["centre"] for q in g], 0)
            if np.linalg.norm(a["centre"] - c) < max(max(q["diameter"] for q in g), a["diameter"]) / 2 and a["reader"] not in {q["reader"] for q in g}: g.append(a); break
        else: groups.append([a])
    return groups


class LIDC:
    """Same interface as ct_laboratory.pipeline.image_datasets.CTRate, plus `nodules` (ground truth)."""

    def __init__(self, root=ROOT, fov_mm=384.0, slice_mm=1.5, nx=512):
        self.root, self.fov, self.dz, self.nx = root, float(fov_mm), float(slice_mm), nx

    def get(self, case, device="cuda"):
        """-> dict(image [X, Y, Z] float32 HU, spacing_mm, labels {"Lung nodule": 0/1}, nodules [...], native {...})"""
        import pydicom
        folder, xml_path = find_series(case, self.root)
        ds = [pydicom.dcmread(f) for f in glob.glob(os.path.join(folder, "*.dcm"))]
        ds.sort(key=lambda q: float(q.ImagePositionPatient[2]))                                  # feet to head: +z is up, as in CT-RATE
        z = np.array([float(q.ImagePositionPatient[2]) for q in ds]); sz = float(np.median(np.diff(z))); sp = float(ds[0].PixelSpacing[0])
        hu = np.stack([q.pixel_array.astype(np.float32) * float(q.RescaleSlope) + float(q.RescaleIntercept) for q in ds], -1)     # [row = y, column = x, z]
        t = torch.from_numpy(hu).permute(1, 0, 2).contiguous().to(device).clamp_min(-1024.0)     # [x, y, z]; values outside the scan circle (-2000 / -3024) -> air
        n_native = t.shape[2]; nz = int(round(n_native * sz / self.dz))
        if abs(sz - self.dz) > 1e-3: t = F.interpolate(t[None, None], size=(t.shape[0], t.shape[1], nz), mode="trilinear", align_corners=False)[0, 0]
        n = int(round(self.fov / sp)); out = torch.full((n, n, t.shape[2]), -1024.0, device=device)
        a = min(n, t.shape[0]); s0 = (t.shape[0] - a) // 2; d0 = (n - a) // 2
        out[d0:d0 + a, d0:d0 + a] = t[s0:s0 + a, s0:s0 + a]
        # ground truth, moved to the reference grid (nx x nx x nz voxels of fov/nx, fov/nx, slice_mm)
        dx = self.fov / self.nx; nodules = []
        for g in merge_readers(read_annotations(xml_path), sp):
            c = np.mean([q["centre"] for q in g], 0)
            to_xy = lambda v: ((v - s0 + d0) + 0.5) * self.nx / n - 0.5                        # native pixel index -> reference voxel index
            to_z = lambda v: (np.interp(v, z, np.arange(n_native)) + 0.5) * nz / n_native - 0.5  # scanner z (mm) -> reference slice index
            ix, iy, iz = to_xy(c[0] / sp), to_xy(c[1] / sp), to_z(c[2])
            contours = [dict(reader=q["reader"], z_vox=float(to_z(zz)), xy_vox=[[float(to_xy(u)), float(to_xy(v))] for u, v in xy]) for q in g for zz, xy in q["outlines"]]
            nodules.append(dict(centre_vox=[float(ix), float(iy), float(iz)], centre_mm=[float(ix * dx), float(iy * dx), float(iz * self.dz)],
                                diameter_mm=float(np.mean([q["diameter"] for q in g])), n_readers=len(g), contours=contours,
                                **{k: float(np.median([q[k] for q in g])) for k in RATINGS}))
        nodules.sort(key=lambda q: (-q["n_readers"], -q["diameter_mm"]))
        native = dict(folder=folder, shape=[int(v) for v in hu.shape], pixel_mm=sp, slice_mm=sz, kvp=float(getattr(ds[0], "KVP", 0) or 0),
                      manufacturer=str(getattr(ds[0], "Manufacturer", "")), kernel=str(getattr(ds[0], "ConvolutionKernel", "")))
        return dict(image=out, spacing_mm=[self.fov / n, self.fov / n, self.dz], labels={"Lung nodule": int(len(nodules) > 0)}, nodules=nodules, native=native)


if __name__ == "__main__":      # python -m ct_laboratory.pipeline.lidc [first [count]]: list patients and their nodules from the XML files alone (fast, no images read)
    import sys, pydicom
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 1; count = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    for i in range(first, first + count):
        case = f"LIDC-IDRI-{i:04d}"
        try: folder, x = find_series(case)
        except FileNotFoundError: continue
        f = sorted(glob.glob(folder + "/*.dcm")); h = pydicom.dcmread(f[0], stop_before_pixels=True); h2 = pydicom.dcmread(f[1], stop_before_pixels=True)
        sp = float(h.PixelSpacing[0]); g = merge_readers(read_annotations(x), sp)
        print(case, f"{len(f)} slices, pixel {sp:.2f} mm, slice {abs(float(h2.ImagePositionPatient[2]) - float(h.ImagePositionPatient[2])):.2f} mm, FOV {sp * h.Columns:.0f} mm |",
              "; ".join(f"{np.mean([q['diameter'] for q in a]):.0f} mm x{len(a)} readers, malignancy {np.median([q['malignancy'] for q in a]):.0f}" for a in sorted(g, key=lambda a: -len(a))))
