"""Streaming CT-RATE training data: parallel downloads -> preprocessed volumes in a bounded in-memory FIFO -> random patches.

    downloader threads   fetch the next volumes of this rank's shard (one volume per patient by default), preprocess exactly as the
                         VCT pipeline does (CTRate.get: true HU, 1.5 mm slices, 384 mm FOV, then 512 x 512 = 0.75 mm), delete the
                         download, and push the volume (u = HU / 1000, float16, CPU) into the FIFO
    FIFO                 at most `buffer` volumes; each volume is used for `uses` patches, then dropped; when the downloads are slower
                         than training the patches simply repeat over the buffered volumes (several passes per download)
    patches              random P^3 crops (z padded with air if the volume is shorter), rejected while > `max_air` of the voxels are air
Only the train split is used; CT-RATE train and valid are patient-disjoint, so the VCT cohort (valid) stays held out.
"""
import os, time, random, threading, collections, traceback
import numpy as np, torch, torch.nn.functional as F
from ..pipeline.image_datasets import CTRate


class CTRateStream:
    def __init__(self, cache_dir, rank=0, world=1, buffer=48, uses=64, workers=8, patch=128, max_air=0.7, one_per_patient=True, seed=0, limit=None, log=print):
        self.ds = CTRate(split="train", keep_downloads=False, inputs_dir=cache_dir); self.P, self.max_air, self.uses, self.cap = patch, max_air, uses, buffer
        cases = self.ds.all_cases(one_per_patient=one_per_patient); random.Random(seed).shuffle(cases); cases = cases[rank::world]
        self.cases = cases[:limit] if limit else cases; self.fifo = collections.deque(); self.lock = threading.Lock(); self.rng = random.Random(seed + 1000 * rank)
        self.stats = dict(downloaded=0, failed=0, dropped=0, patches=0, passes=0); self.log = log; self._next = 0; self._stop = False
        self.threads = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]; [t.start() for t in self.threads]

    def _take(self):
        with self.lock:
            if self._next >= len(self.cases): self._next = 0; self.stats["passes"] += 1     # the shard is exhausted: start another pass over it
            c = self.cases[self._next]; self._next += 1; return c

    def _work(self):
        while not self._stop:
            with self.lock: self._pending = getattr(self, "_pending", 0)
            while len(self.fifo) + self._pending >= self.cap and not self._stop: time.sleep(0.5)
            with self.lock: self._pending += 1                                              # reserve a slot so parallel downloads do not overshoot the cap
            c = self._take()
            try:
                d = self.ds.get(c, device="cpu"); x = d["image"]
                x = F.interpolate((x + 1024.0).permute(2, 0, 1)[None], size=(512, 512), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) - 1024.0
                v = (x / 1000.0).clamp(-1.024, 3.0).half().contiguous()
                with self.lock: self.fifo.append([c, v, self.uses]); self.stats["downloaded"] += 1; self._pending -= 1
            except Exception:
                with self.lock: self.stats["failed"] += 1; self._pending -= 1
                self.log("download/preprocess failed", c, traceback.format_exc().splitlines()[-1])

    def wait(self, n=1, timeout=3600):
        t0 = time.time()
        while len(self.fifo) < n and time.time() - t0 < timeout: time.sleep(1)

    def _crop(self, v):
        P = self.P; X, Y, Z = v.shape
        if Z < P: v = torch.cat([v, torch.full((X, Y, P - Z), -1.0, dtype=v.dtype)], 2); Z = P
        for _ in range(20):
            i, j, k = self.rng.randint(0, X - P), self.rng.randint(0, Y - P), self.rng.randint(0, Z - P); p = v[i:i + P, j:j + P, k:k + P]
            if (p < -0.9).float().mean() <= self.max_air: break
        return p

    def batch(self, B, device="cuda"):
        """B random patches [B, 1, P, P, P] float32 on `device` (blocks until a volume is buffered)."""
        self.wait(1); out = []
        with self.lock:
            for _ in range(B):
                e = self.fifo[self.rng.randrange(len(self.fifo))]; out.append(self._crop(e[1])); e[2] -= 1; self.stats["patches"] += 1
            for e in [e for e in self.fifo if e[2] <= 0]:
                if len(self.fifo) > 1: self.fifo.remove(e); self.stats["dropped"] += 1
        return torch.stack(out)[:, None].to(device, non_blocking=True).float()

    def close(self): self._stop = True


def fixed_val_patches(cases, local_root=None, cache_dir="/app/inputs", patch=128, per_case=2, seed=0):
    """Deterministic held-out patches from CT-RATE valid cases (u units, CPU)."""
    ds = CTRate(split="valid", local_root=local_root, keep_downloads=False, inputs_dir=cache_dir); rng = random.Random(seed); out = []
    for c in cases:
        x = ds.get(c, device="cpu")["image"]; x = F.interpolate((x + 1024.0).permute(2, 0, 1)[None], size=(512, 512), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) - 1024.0
        v = x / 1000.0; n = 0
        while n < per_case:
            Z = v.shape[2]; i, j, k = rng.randint(64, 512 - patch - 64), rng.randint(64, 512 - patch - 64), rng.randint(0, max(0, Z - patch))
            p = v[i:i + patch, j:j + patch, k:k + patch]
            if p.shape[2] == patch and (p < -0.9).float().mean() < 0.5: out.append(p.clone()); n += 1
    return torch.stack(out)[:, None]
