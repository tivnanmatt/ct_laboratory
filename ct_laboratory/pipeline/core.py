"""Pipeline runner: config loading, one case, all cases (one worker per GPU), precompute, aggregate."""
import os, sys, json, time, inspect, subprocess, traceback, zlib, re
import yaml, torch, torch.nn.functional as F
from ..random_variable.core import ConditionalRandomVariable


class Deterministic(ConditionalRandomVariable):
    """A conditional random variable that is a function of its parent: `sample(given)` runs the function.
    Its density is a point mass, so `log_prob` is not defined."""

    def sample(self, given):  # pragma: no cover - abstract
        raise NotImplementedError

    def log_prob(self, x, given):
        raise NotImplementedError(f"{type(self).__name__} is deterministic: log_prob is a point mass and is not defined")


# ------------------------------------------------------------------ config
def _build(spec, inputs_dir):
    from ..config import _load_class
    cls = _load_class(spec["class"]); params = dict(spec.get("params") or {})
    if "inputs_dir" in inspect.signature(cls.__init__).parameters: params.setdefault("inputs_dir", inputs_dir)
    return cls(**params)


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg; self.inputs = cfg.get("inputs_dir", "/app/inputs"); out = cfg.get("output") or {}
        self.out = out.get("dir", "/app/outputs"); self.save = set(out.get("save") or ["metrics"])
        bad = self.save - {"metrics", "images", "sinograms"}
        if bad: raise ValueError(f"output.save: unknown {sorted(bad)}; choose from metrics, images, sinograms")
        self.dataset = _build(cfg["image_dataset"], self.inputs); self.simulator = _build(cfg["simulator"], self.inputs)
        # one reconstructor (arms named by dose) or a mapping name -> spec (arms named <name>_<dose>, reconstructors run one after another)
        specs = cfg["reconstructors"] if "reconstructors" in cfg else {None: cfg["reconstructor"]}
        self.reconstructors = {k: _build(v, self.inputs) for k, v in specs.items()}; self.reconstructor = next(iter(self.reconstructors.values()))
        self.metrics = [_build(m, self.inputs) for m in cfg.get("metrics") or []]

    def cases(self):
        c = self.cfg.get("cases", "all")
        if c == "all": c = self.dataset.all_cases()
        elif isinstance(c, str): c = [ln.strip() for ln in open(c) if ln.strip() and not ln.startswith("#")]
        c = [s[:-7] if s.endswith(".nii.gz") else s for s in c]
        r = self.cfg.get("case_range")
        return c[r[0]:r[0] + r[1]] if r else c


def load_config(path):
    return Pipeline(yaml.safe_load(open(path)))


def _seed(case, dose_index):
    m = re.search(r"_(\d+)_", case)
    return (int(m.group(1)) if m else zlib.crc32(case.encode()) % 10 ** 6) * 100 + dose_index


# ------------------------------------------------------------------ one case
@torch.no_grad()
def run_case(pl, case, device="cuda", log=print):
    """image dataset -> simulator -> reconstructor -> metrics for one case; writes <out>/<case>/metrics.json (+ images, sinograms)."""
    from .dicom import write_series
    t0 = time.time(); folder = os.path.join(pl.out, case); os.makedirs(folder, exist_ok=True)
    d = pl.dataset.get(case, device=device); x = d["image"]; rec = pl.reconstructor; n_z = x.shape[2]
    ref = F.interpolate((x + 1024.0).permute(2, 0, 1)[None], size=(rec.nx, rec.nx), mode="bilinear", align_corners=False)[0].permute(1, 2, 0) - 1024.0   # image on the reconstruction grid
    sp = rec.grid_spacing_mm; arms = {}; timing = {}
    arms["reference"] = {}
    for m in pl.metrics:
        if m.on_reference: arms["reference"].update(m.sample(dict(image=ref, reference=None, spacing_mm=sp, labels=d["labels"])))
    if "images" in pl.save: write_series(ref.cpu().numpy(), sp, f"{folder}/reference/dicom", case, "reference (original image on the reconstruction grid)")
    t1 = time.time(); clean = pl.simulator.expectation(d); del x; d["image"] = None; torch.cuda.empty_cache(); timing["projection_s"] = round(time.time() - t1, 2)
    for rname, rec in pl.reconstructors.items():
        t1 = time.time(); rec.prepare(n_z, device); timing[f"setup_s{'' if rname is None else '_' + rname}"] = round(time.time() - t1, 2)
        for di, dose_arm in enumerate(pl.simulator.arm_names()):
            arm = dose_arm if rname is None else f"{rname}_{dose_arm}"
            if os.path.exists(f"{folder}/{arm}/arm.json"): arms[arm] = json.load(open(f"{folder}/{arm}/arm.json")); log(f"{case} {arm} already done"); continue
            y = pl.simulator.sample(d, dose_index=di, seed=_seed(case, di), expectation=clean)
            if "sinograms" in pl.save:
                import numpy as np; os.makedirs(f"{folder}/{arm}", exist_ok=True); np.save(f"{folder}/{arm}/sinogram.npy", y.cpu().numpy())
            if hasattr(rec, "set_measurement"): rec.set_measurement(i0=pl.simulator.i0(di), mAs_per_rotation=pl.simulator.doses[di])
            t1 = time.time(); xh = rec.sample(y); del y; torch.cuda.synchronize(); tr = time.time() - t1
            res = {"mAs_per_rotation": pl.simulator.doses[di], "reconstruction_s": round(tr, 2)}
            if rname is not None: res["reconstructor"] = rname
            for m in pl.metrics: res.update(m.sample(dict(image=xh, reference=ref, spacing_mm=sp, labels=d["labels"])))
            if "images" in pl.save: write_series(xh.cpu().numpy(), sp, f"{folder}/{arm}/dicom", case, f"static CT simulation {arm}")
            if getattr(rec, "history", None) is not None: res["history"] = rec.history; rec.history = None
            if len(pl.reconstructors) > 1:      # per-arm checkpoint: long generative arms are not redone after a restart
                os.makedirs(f"{folder}/{arm}", exist_ok=True); json.dump(res, open(f"{folder}/{arm}/arm.json", "w"), indent=1)
            arms[arm] = res; del xh; torch.cuda.empty_cache(); log(f"{case} {arm} recon {tr:.1f}s")
        rec.release()
    del clean; torch.cuda.empty_cache()
    out = dict(case=case, study=pl.cfg.get("study"), n_slices=n_z, grid_spacing_mm=sp, labels=d["labels"], arms=arms, seconds=round(time.time() - t0, 1), timing=timing)
    json.dump(out, open(f"{folder}/metrics.json.tmp", "w"), indent=1); os.replace(f"{folder}/metrics.json.tmp", f"{folder}/metrics.json")
    return out


# ------------------------------------------------------------------ all cases
def run(config_path, shard=None, gpus=None):
    """Run every unfinished case.  Without `shard`, start one worker process per GPU and wait."""
    if shard is None:
        n = torch.cuda.device_count() if gpus is None else int(gpus)
        if n <= 1: return run(config_path, shard=(0, 1))
        out = (yaml.safe_load(open(config_path)).get("output") or {}).get("dir", "/app/outputs"); os.makedirs(f"{out}/logs", exist_ok=True); procs = []
        for i in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
            procs.append(subprocess.Popen([sys.executable, "-u", "-m", "ct_laboratory.pipeline.core", "run", config_path, "--shard", f"{i}/{n}"], env=env,
                                          stdout=open(f"{out}/logs/worker_{i}.log", "a"), stderr=subprocess.STDOUT))
        print(f"{n} workers started; logs in {out}/logs", flush=True); rc = [p.wait() for p in procs]; print("workers finished, exit codes", rc, flush=True); return max(rc)
    pl = load_config(config_path); os.makedirs(pl.out, exist_ok=True); cases = pl.cases()[shard[0]::shard[1]]
    todo = [c for c in cases if not os.path.exists(os.path.join(pl.out, c, "metrics.json"))]
    def log(*m): print(time.strftime("%H:%M:%S"), *m, flush=True)
    log(f"worker {shard[0]}/{shard[1]}: {len(todo)} of {len(cases)} cases to do"); failed = 0
    for i, c in enumerate(todo):
        try:
            r = run_case(pl, c, log=log); log(f"[{i + 1}/{len(todo)}] {c} done in {r['seconds']:.0f}s")
        except Exception:
            failed += 1; os.makedirs(os.path.join(pl.out, c), exist_ok=True); open(os.path.join(pl.out, c, "error.txt"), "w").write(traceback.format_exc()); log(f"[{i + 1}/{len(todo)}] {c} FAILED: {traceback.format_exc().splitlines()[-1]}")
            for r in pl.reconstructors.values(): r.release()
    log(f"worker {shard[0]}/{shard[1]} finished; {failed} failed"); return 1 if failed else 0


def precompute(config_path):
    """One-time shared inputs (preconditioner files, model checkpoints) -> inputs dir.  Safe to re-run."""
    pl = load_config(config_path)
    for obj in [pl.simulator] + list(pl.reconstructors.values()) + pl.metrics:
        if hasattr(obj, "precompute"): obj.precompute(log=lambda *m: print(time.strftime("%H:%M:%S"), *m, flush=True))


def aggregate(config_path):
    from .statistics import aggregate as agg
    cfg = yaml.safe_load(open(config_path)); return agg((cfg.get("output") or {}).get("dir", "/app/outputs"), **(cfg.get("statistics") or {}))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="ctlab pipeline"); ap.add_argument("action", choices=["run", "precompute", "aggregate"]); ap.add_argument("config")
    ap.add_argument("--shard", default=None, help="i/n: run cases i, i+n, ... in this process (set by the multi-GPU launcher)"); ap.add_argument("--gpus", type=int, default=None)
    a = ap.parse_args(argv)
    if a.action == "run": sys.exit(run(a.config, tuple(int(v) for v in a.shard.split("/")) if a.shard else None, a.gpus))
    elif a.action == "precompute": precompute(a.config)
    else: aggregate(a.config)


if __name__ == "__main__":
    main()
