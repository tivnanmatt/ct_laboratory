"""Image datasets: `get(case_id)` returns one image and its labels.  Cases are chosen by ID (systematically), never sampled."""
import os
import numpy as np, torch, torch.nn.functional as F


class CTRate:
    """CT-RATE chest CT (Hugging Face `ibrahimhamamci/CT-RATE`, gated: needs HF_TOKEN with access).

    Only the requested volume is fetched.  `local_root` (a folder holding `dataset/<split>_fixed/...`) is used when the file is
    already there; otherwise it is downloaded to `<inputs>/ct_rate` and removed after the case unless `keep_downloads`.
    The volume (true HU) is resampled to `slice_mm` slices, 1024 matrices are 2 x 2 averaged, and it is centre-cropped / padded
    (-1024 HU) to a `fov_mm` square, so the object lies inside the reconstruction grid.
    """
    REPO = "ibrahimhamamci/CT-RATE"; REVISION = "546640db5d4674f6e6b36d40d2cfcd57c8b39e21"

    def __init__(self, split="valid", fov_mm=384.0, slice_mm=1.5, local_root=None, keep_downloads=False, inputs_dir="/app/inputs"):
        self.split, self.fov, self.dz, self.local_root, self.keep = split, float(fov_mm), float(slice_mm), local_root, keep_downloads
        self.cache = os.path.join(inputs_dir, "ct_rate"); self._labels = None; self._tmp = []

    def _fetch(self, rel):
        if self.local_root and os.path.exists(os.path.join(self.local_root, rel)): return os.path.join(self.local_root, rel), False
        from huggingface_hub import hf_hub_download
        return hf_hub_download(self.REPO, rel, repo_type="dataset", revision=self.REVISION, local_dir=self.cache), True

    def _rel(self, case):
        p = case.split("_"); return f"dataset/{self.split}_fixed/{p[0]}_{p[1]}/{p[0]}_{p[1]}_{p[2]}/{case}.nii.gz"

    def labels(self, case):
        if self._labels is None:
            import pandas as pd
            f, _ = self._fetch(f"dataset/multi_abnormality_labels/{self.split}_predicted_labels.csv"); self._labels = pd.read_csv(f).set_index("VolumeName")
        return {k: int(v) for k, v in self._labels.loc[case + ".nii.gz"].items()}

    def all_cases(self, one_per_patient=True):
        """Every case of the split, in label-file order; by default the first volume of each patient."""
        self.labels_frame = None
        import pandas as pd
        f, _ = self._fetch(f"dataset/multi_abnormality_labels/{self.split}_predicted_labels.csv"); names = [n[:-7] for n in pd.read_csv(f).VolumeName]
        if not one_per_patient: return names
        seen, out = set(), []
        for n in sorted(names, key=lambda s: (int(s.split("_")[1]), s)):
            if n.split("_")[1] not in seen: seen.add(n.split("_")[1]); out.append(n)
        return out

    def get(self, case, device="cuda"):
        """-> dict(image [X, Y, Z] float32 HU on `device`, spacing_mm [dx, dy, dz], labels {finding: 0/1})"""
        import nibabel as nib
        path, tmp = self._fetch(self._rel(case))
        img = nib.load(path); hu = np.asarray(img.dataobj, dtype=np.float32); sp = [float(v) for v in img.header.get_zooms()[:3]]
        if tmp and not self.keep: os.remove(path)
        t = torch.from_numpy(hu).to(device)
        if t.shape[0] > 600:
            t = F.avg_pool2d(t.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0); sp = [sp[0] * 2, sp[1] * 2, sp[2]]
        if abs(sp[2] - self.dz) > 1e-3:
            nz = int(round(t.shape[2] * sp[2] / self.dz))
            t = F.interpolate(t[None, None], size=(t.shape[0], t.shape[1], nz), mode="trilinear", align_corners=False)[0, 0]
        n = int(round(self.fov / sp[0])); out = torch.full((n, n, t.shape[2]), -1024.0, device=device)
        a = min(n, t.shape[0]); s0 = (t.shape[0] - a) // 2; d0 = (n - a) // 2
        b = min(n, t.shape[1]); s1 = (t.shape[1] - b) // 2; d1 = (n - b) // 2
        out[d0:d0 + a, d1:d1 + b] = t[s0:s0 + a, s1:s1 + b]
        return dict(image=out, spacing_mm=[self.fov / n, self.fov / n, self.dz], labels=self.labels(case))
