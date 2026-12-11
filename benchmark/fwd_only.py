"""Time the rolling-window fwd and adj only (same projector as rolling_window_speed.py), print kernel times.  usage: fwd_only.py <inputs> [reps]"""
import sys, json, time, numpy as np, torch
from ct_laboratory.reconstruction import ProjectorSpec, StepAndShootGeometry
import ct_laboratory.tomography.voxel_projector_3d_cuda as vc
inp = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 2; dev = "cuda:0"
meta = json.load(open(f"{inp}/meta.json")); geom = StepAndShootGeometry.load(f"{inp}/geometry.pt")
sv = torch.from_numpy(np.load(f"{inp}/static_valid.npy")).view(geom.n_view, geom.n_u, geom.n_v)
op = ProjectorSpec("kyoto_20261030", nx=512, B=1, dz_slice=float(geom.dz_rot) / 2, fov=300.0, n_win=64, rotations=list(meta["rotations"]),
                   cache="column", mask="cylinder").build(geom, [dev], valid=sv)
g = torch.Generator(device=dev).manual_seed(0)
x = torch.nn.functional.avg_pool3d(torch.rand((1, 1) + tuple(op.shape), device=dev, generator=g), 5, 1, 2)[0, 0].contiguous()
y = torch.rand((op.R, op.n_ray), device=dev, generator=g)
print("ext", vc._C.__file__, "torch", torch.__version__, torch.version.cuda, flush=True)
for name, f in (("fwd", lambda: op.fwd(x)), ("adj", lambda: op.adj(y))):
    f(); torch.cuda.synchronize(); ts = []
    for _ in range(reps):
        t = time.time(); f(); torch.cuda.synchronize(); ts.append(time.time() - t)
    print(f"{name} {np.median(ts):.3f} s", flush=True)
