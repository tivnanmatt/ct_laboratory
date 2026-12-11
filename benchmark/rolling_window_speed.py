"""Speed and accuracy of the rolling-window (multi-rotation) projector options on a real step-and-shoot scan geometry.

    python benchmark/rolling_window_speed.py <inputs dir> <out dir> [--configs default,fp16,il,il_fp16,...] [--threads 128,256,512]
           [--chunks-back 8,16] [--chunks-fwd 4,8] [--reps 3]

<inputs dir> holds geometry.pt (StepAndShootGeometry), static_valid.npy and meta.json (rotations), as written by the ramp-FBP study
(/data/sessions/recon/ramp_physical_1209/in_kyoto).  Every configuration runs fwd(x), adj(y) and normal(x, w) on a fixed random-smooth
volume / sinogram and is compared with the default configuration (relative RMS and max error).  Results: <out dir>/results.json.
"""
import argparse, json, os, time, itertools
import numpy as np, torch
import ct_laboratory
from ct_laboratory.reconstruction import ProjectorSpec, StepAndShootGeometry

CONFIGS = {   # name -> (fused_layout, back_dtype)
    "default": ("batch", torch.float32),
    "fp16": ("batch", torch.float16),
    "il": ("interleaved", torch.float32),
    "il_fp16": ("interleaved", torch.float16),
    "mix": ("back_interleaved", torch.float32),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs"); ap.add_argument("out")
    ap.add_argument("--configs", default="default,fp16,il,il_fp16"); ap.add_argument("--threads", default="256")
    ap.add_argument("--chunks-back", default="16"); ap.add_argument("--chunks-fwd", default="4"); ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--nx", type=int, default=512); ap.add_argument("--skip-normal", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda:0"
    meta = json.load(open(f"{a.inputs}/meta.json")); geom = StepAndShootGeometry.load(f"{a.inputs}/geometry.pt")
    sv = torch.from_numpy(np.load(f"{a.inputs}/static_valid.npy")).view(geom.n_view, geom.n_u, geom.n_v)
    t = time.time()
    op = ProjectorSpec("kyoto_20261030", nx=a.nx, B=1, dz_slice=float(geom.dz_rot) / 2, fov=300.0, n_win=64, rotations=list(meta["rotations"]),
                       cache="column", mask="cylinder").build(geom, [dev], valid=sv)
    torch.cuda.synchronize(); print(f"ct_laboratory {ct_laboratory.version_info()}; projector {op.shape}, {op.R} rotations, build {time.time() - t:.1f} s, {torch.cuda.get_device_name(0)}", flush=True)
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.nn.functional.avg_pool3d(torch.rand((1, 1) + tuple(op.shape), device=dev, generator=g), 5, 1, 2)[0, 0].contiguous()
    y = torch.rand((op.R, op.n_ray), device=dev, generator=g); w = y   # weights for normal(): any positive field

    def timed(f):
        f(); torch.cuda.synchronize(); ts = []
        for _ in range(a.reps):
            t = time.time(); r = f(); torch.cuda.synchronize(); ts.append(time.time() - t)
        return r, float(np.median(ts))

    def err(r, ref):
        r = r.cpu(); d = (r - ref).float(); return dict(rel_rms=float(d.norm() / ref.norm()), rel_max=float(d.abs().max() / ref.abs().max()))

    ref = {}; rows = []
    combos = list(itertools.product(a.configs.split(","), [int(v) for v in a.threads.split(",")], [int(v) for v in a.chunks_fwd.split(",")], [int(v) for v in a.chunks_back.split(",")]))
    for name, thr, cf, cb in combos:
        layout, bdt = CONFIGS[name]; op.A.fused_layout, op.A.back_dtype, op.A.fused_threads = layout, bdt, thr; op.chunk_fwd, op.chunk_back = cf, cb
        try:
            rf, tf = timed(lambda: op.fwd(x)); ra, ta = timed(lambda: op.adj(y))
            rn, tn = (None, float("nan")) if a.skip_normal else timed(lambda: op.normal(x, w))
        except RuntimeError as e:
            print(f"{name} threads {thr} chunks {cf}/{cb}: {str(e).splitlines()[0]}", flush=True); torch.cuda.empty_cache(); continue
        if not ref:
            ref = dict(fwd=rf.cpu(), adj=ra.cpu(), normal=None if rn is None else rn.cpu())   # references on the host
        row = dict(config=name, threads=thr, chunk_fwd=cf, chunk_back=cb, t_fwd=tf, t_adj=ta, t_normal=tn,
                   err_fwd=err(rf, ref["fwd"]), err_adj=err(ra, ref["adj"]), err_normal=None if rn is None else err(rn, ref["normal"]))
        rows.append(row); json.dump(dict(version=ct_laboratory.version_info(), gpu=torch.cuda.get_device_name(0), rows=rows), open(f"{a.out}/results.json", "w"), indent=1)
        print(f"{name:8s} thr {thr:4d} chunks {cf:2d}/{cb:2d}: fwd {tf:6.3f} s  adj {ta:6.3f} s  normal {tn:6.3f} s   "
              f"err fwd {row['err_fwd']['rel_rms']:.1e} adj {row['err_adj']['rel_rms']:.1e}" + ("" if rn is None else f" normal {row['err_normal']['rel_rms']:.1e}"), flush=True)
        del rf, ra, rn; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
