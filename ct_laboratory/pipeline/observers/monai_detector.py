"""MONAI model-zoo `lung_nodule_ct_detection` (RetinaNet 3D, ResNet50-FPN, LUNA16 fold 0) as a nodule observer.

Bundle: HF `MONAI/lung_nodule_ct_detection` v0.6.9, Apache-2.0 (weights trained on LUNA16, CC BY 4.0 / LIDC-IDRI CC BY 3.0).
Reported LUNA16 fold-0: mAP 0.852, AP@IoU0.1 0.858, AR 1.0.

Pipeline = the bundle's own configs/inference.json, built with monai.bundle.ConfigParser:
network/anchor generator/detector + box selector (score_thresh 0.02, NMS 0.22, top 300) + sliding-window
inferer (512x512x192, overlap 0.25) + preprocessing transforms (EnsureChannelFirst, Orientation RAS,
Spacing 0.703125 x 0.703125 x 1.25 mm, ScaleIntensityRange [-1024, 300] -> [0, 1], clip). The image is fed as an
in-memory MetaTensor (LoadImaged skipped), with an LPS-array affine diag(-sx, -sy, sz) in nibabel RAS world.
Run under AMP like the bundle's evaluator.

Input convention: hu[x, y, z] in CT-RATE valid_fixed NIfTI array order (LPS), spacing (sx, sy, sz) mm.
Output: p_nodule = max box score (0 if no box above 0.02), n_det_050 = #boxes with score >= 0.5, plus boxes
(world centre x, y, z in RAS mm relative to the volume origin, w, h, d in mm) and scores.
Used by projects/lidc_static_ct_exposure_sweep/4_monai_detector.py.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

DEPS = os.path.join(os.environ.get("CTLAB_OBSERVER_DEPS", "/cache/deps"), "monaidet")      # pytorch-ignite, installed there with pip --target (not in the image)
BUNDLE = os.environ.get("MONAIDET_BUNDLE", "/models/monaidet")      # the MONAI model-zoo bundle (configs, scripts, weights)


class MonaiDetObserver:
    def __init__(self, device="cuda:0", amp=True):
        from monai.bundle import ConfigParser
        if DEPS not in sys.path:
            sys.path.insert(0, DEPS)            # pytorch-ignite, needed by the bundle scripts
        if BUNDLE not in sys.path:
            sys.path.insert(0, BUNDLE)          # bundle's `scripts` package (RetinaNetInferer)
        p = ConfigParser()
        p.read_config(os.path.join(BUNDLE, "configs/inference.json"))
        p["bundle_root"] = BUNDLE
        p["device"] = f"$torch.device('{device}')"
        # in-memory input: drop both LoadImaged, keep Spacingd enabled (raw = not pre-resampled)
        p["whether_raw_luna16"] = True
        p["preprocessing"]["transforms"] = [t for t in p["preprocessing"]["transforms"] if t["_target_"] != "LoadImaged"]   # no file reader (it would need itk)
        self.device = torch.device(device)
        self.amp = amp and self.device.type == "cuda"
        self.network = p.get_parsed_content("network")
        sd = torch.load(os.path.join(BUNDLE, "models/model.pt"), map_location=self.device, weights_only=False)
        self.network.load_state_dict(sd.get("model", sd) if isinstance(sd, dict) and "model" in sd else sd)
        self.network.eval()
        self.detector = p.get_parsed_content("detector")
        for op in p.get_parsed_content("detector_ops"):   # executes set_target_keys / box selector / sw inferer
            pass
        self.inferer = p.get_parsed_content("inferer")
        # The bundle's sliding window is 512 x 512 x 192; in this image that needs more than the 24 GB of an RTX 4090, so a smaller
        # window is used (same network, same overlap; box scores differ from the full window by a few hundredths).
        self.detector.inferer.roi_size = tuple(int(v) for v in os.environ.get("MONAIDET_WINDOW", "384,384,160").split(","))
        self.pre = p.get_parsed_content("preprocessing")

    def preprocess(self, hu, spacing_xyz_mm):
        from monai.data import MetaTensor
        if isinstance(hu, torch.Tensor):
            hu = hu.detach().float().cpu().numpy()
        sx, sy, sz = (float(s) for s in spacing_xyz_mm)
        aff = torch.tensor(np.diag([-sx, -sy, sz, 1.0]), dtype=torch.float64)
        img = MetaTensor(torch.from_numpy(np.ascontiguousarray(hu, dtype=np.float32)), affine=aff,
                         meta={"original_channel_dim": float("nan"), "space": "RAS"})
        return self.pre({"image": img})["image"]

    @torch.no_grad()
    def predict(self, hu, spacing_xyz_mm) -> dict:
        x = self.preprocess(hu, spacing_xyz_mm)
        inp = [x.to(self.device)]
        with torch.autocast("cuda", enabled=self.amp):
            out = self.inferer(inp, self.network)[0]
        s = out["label_scores"].float().cpu().numpy()
        b = out["box"].float().cpu().numpy()                   # xyzxyz in preprocessed voxel coords
        order = np.argsort(-s); s, b = s[order], b[order]
        sp = np.array([0.703125, 0.703125, 1.25])
        cen = (b[:, :3] + b[:, 3:]) / 2 * sp; size = (b[:, 3:] - b[:, :3]) * sp
        return dict(p_nodule=float(s[0]) if len(s) else 0.0, n_det_050=int((s >= 0.5).sum()),
                    n_det_030=int((s >= 0.3).sum()), scores=s.tolist(),
                    boxes_vox=b.tolist(), centre_mm=cen.tolist(), size_mm=size.tolist())


_MODEL = None


def predict(hu, spacing, model: MonaiDetObserver | None = None) -> dict:
    """hu[x, y, z] (LPS array order), spacing (sx, sy, sz) mm -> {'p_nodule', 'n_det_050', ...}."""
    global _MODEL
    if model is None:
        if _MODEL is None:
            _MODEL = MonaiDetObserver("cuda:0" if torch.cuda.is_available() else "cpu")
        model = _MODEL
    return model.predict(hu, spacing)


