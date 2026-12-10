"""Timing gate for a reconstruction with Monte Carlo scatter inside the measurement model (one rotation, one patient).
Times each piece once: MC-GPU run, path-score gradient, projector pair on two reconstruction grids, polyenergetic model evaluation.
    python recon_gate.py --prep prep.pt --out OUT"""
import argparse, json, os, time
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument("--prep", default="prep.pt"); p.add_argument("--out", default="out"); p.add_argument("--n_source", type=int, default=200); p.add_argument("--hist", type=float, default=2e8)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; E = np.arange(0.5, 150, 1.0); T = {}
def tic(): torch.cuda.synchronize(); return time.time()
from ct_laboratory.pipeline.static_ring import RING, ring_views
from ct_laboratory.tomography.voxel_projector_3d_module import VoxelProjector3D
from ct_laboratory.physics.xray.materials import PECSBasis
from ct_laboratory.physics.xray.source.source_models import SpekpyXraySource
from ct_laboratory.physics.xray.attenuation.operators.fixed_attenuator import UniformAluminumFilter
from ct_laboratory.physics.xray.detector.detector_models import UniformGOSInteraction, EnergyIntegratingCTDetector
from ct_laboratory.physics.xray.blur.blur_models import IdentityBlurOperator
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, MCGPU, MonteCarloScatterModel
from ct_laboratory.physics.xray.xray_system.xray_system import XraySystem
d = torch.load(a.prep, weights_only=False); hu = d["hu"].to(dev); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]
tissue = TissueModel(E); k, rho = tissue.classify(hu, lab, d["names"]); M = torch.diag(torch.tensor([v, v, v])); b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -(nz - 1) / 2 * v])
views, pairs = ring_views(a.n_source, RING, dev); Et = torch.as_tensor(E, dtype=torch.float32, device=dev); src = SpekpyXraySource(kvp=120.0, dk=1.0, n_bins=len(E)).to(dev); flt = UniformAluminumFilter(Et * 1e3, 2.5).to(dev)
basis = PECSBasis(E).to(dev); mc = MonteCarloScatterModel(views, pairs, RING["n_u"], RING["n_v"], RING["pitch_u"], RING["pitch_v"], E, histories=a.hist, mcgpu=MCGPU(work=os.path.join(a.out, "mc")))
sysm = XraySystem(Et, basis, src, flt, IdentityBlurOperator(), UniformGOSInteraction(Et * 1e3, 0.5).to(dev), EnergyIntegratingCTDetector(Et).to(dev), scatter_op=mc, target_counts=2.3e6).to(dev)
resp = sysm.detector_op(sysm.interaction_op(torch.eye(len(E), device=dev)[:, None, :])).reshape(-1); nray = views.shape[0] * RING["n_u"] * RING["n_v"]; T["rays"] = nray; T["mc_grid"] = [nx, ny, nz]

# 1. Monte Carlo run and the gradient along its logged paths
rho = rho.clone().requires_grad_(True); mc.set_object(k, rho, M, b)
for rep in range(2):
    mc._simkey = None; t = tic(); pr = mc.probability(); T[f"mc_forward_s_{rep}"] = tic() - t; T["mc_seconds_reported"] = float(mc.last["seconds"]); T["log_records"] = int(len(mc.last["rec"]["view"]))
    t = tic(); s = pr @ resp; T[f"signal_s_{rep}"] = tic() - t; g = torch.randn_like(s)
    t = tic(); (s * g).sum().backward(); T[f"mc_gradient_s_{rep}"] = tic() - t; rho.grad = None; del pr, s, g; torch.cuda.empty_cache(); print(T, flush=True)
mc.set_object(k, rho.detach(), M, b); torch.cuda.empty_cache()

# 2. projector pair and polyenergetic model on two reconstruction grids
w = torch.rand(len(E), device=dev); w /= w.sum(); be = torch.linspace(0.05, 0.015, len(E), device=dev)
for name, (n, nzr, dx, dz) in dict(grid_3mm=(140, 12, 3.0, 3.0), grid_trial=(512, 20, 0.75, 1.5)).items():
    Mr = torch.diag(torch.tensor([dx, dx, dz])); br = torch.tensor([-(n - 1) / 2 * dx, -(n - 1) / 2 * dx, -(nzr - 1) / 2 * dz]); t = tic()
    P = VoxelProjector3D(n, n, nzr, Mr, br, views, device=dev, backend="cuda", cache="column"); x = torch.rand(n, n, nzr, device=dev); y = P.forward_project(x).reshape(-1); T[name + "_build_and_first_s"] = tic() - t
    t = tic()
    for _ in range(5): y = P.forward_project(x).reshape(-1)
    T[name + "_forward_s"] = (tic() - t) / 5; t = tic()
    for _ in range(5): z = P.back_project(y.contiguous())
    T[name + "_back_s"] = (tic() - t) / 5; t = tic(); f = torch.zeros_like(y); gg = torch.zeros_like(y)
    for e in range(len(E)): q = w[e] * torch.exp(-be[e] * y); f += q; gg -= be[e] * q
    T[name + "_poly_model_s"] = tic() - t; del P, x, y, z, f, gg; torch.cuda.empty_cache(); print(T, flush=True)
T["gpu"] = torch.cuda.get_device_name(0); json.dump(T, open(os.path.join(a.out, "gate.json"), "w"), indent=1); print("done")
