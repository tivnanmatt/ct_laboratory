"""Profile one rolling-window fwd/adj on <inputs dir>: top CUDA kernels + CPU ops (why is fwd slow on some machines?)."""
import sys, json, time, numpy as np, torch
from ct_laboratory.reconstruction import ProjectorSpec, StepAndShootGeometry
inp = sys.argv[1]; dev = "cuda:0"
meta = json.load(open(f"{inp}/meta.json")); geom = StepAndShootGeometry.load(f"{inp}/geometry.pt")
sv = torch.from_numpy(np.load(f"{inp}/static_valid.npy")).view(geom.n_view, geom.n_u, geom.n_v)
op = ProjectorSpec("kyoto_20261030", nx=512, B=1, dz_slice=float(geom.dz_rot) / 2, fov=300.0, n_win=64, rotations=list(meta["rotations"]),
                   cache="column", mask="cylinder").build(geom, [dev], valid=sv)
x = torch.rand(tuple(op.shape), device=dev); y = torch.rand((op.R, op.n_ray), device=dev)
op.fwd(x); op.adj(y); torch.cuda.synchronize()
from torch.profiler import profile, ProfilerActivity
for name, f in (("fwd", lambda: op.fwd(x)), ("adj", lambda: op.adj(y))):
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        t = time.time(); f(); torch.cuda.synchronize(); print(name, f"{time.time() - t:.2f} s")
    print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=8, max_name_column_width=60))
