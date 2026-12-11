"""Build the benchmark projector and save every tensor the fused forward kernel receives (geometry args, column cache) + launch settings, to compare
two environments.  usage: dump_fwd_inputs.py <inputs> <out.pt>"""
import sys, json, numpy as np, torch
from ct_laboratory.reconstruction import ProjectorSpec, StepAndShootGeometry
inp, out = sys.argv[1:3]; dev = "cuda:0"
meta = json.load(open(f"{inp}/meta.json")); geom = StepAndShootGeometry.load(f"{inp}/geometry.pt")
sv = torch.from_numpy(np.load(f"{inp}/static_valid.npy")).view(geom.n_view, geom.n_u, geom.n_v)
op = ProjectorSpec("kyoto_20261030", nx=512, B=1, dz_slice=float(geom.dz_rot) / 2, fov=300.0, n_win=64, rotations=list(meta["rotations"]),
                   cache="column", mask="cylinder").build(geom, [dev], valid=sv)
A = op.A; d = {}
for i, t in enumerate(A._fused_args()):
    d[f"arg{i}"] = t.cpu() if torch.is_tensor(t) else t
d["settings"] = {k: str(getattr(op, k, None)) for k in ("chunk_fwd", "chunk_back", "R", "shape", "n_ray")}
d["A"] = {k: str(v) for k, v in vars(A).items() if not torch.is_tensor(v)}
torch.save(d, out); print({k: (tuple(v.shape), str(v.dtype)) for k, v in d.items() if torch.is_tensor(v)})
