"""Where the time of one Monte Carlo scatter run goes, against the number of histories (one rotation, one patient).
    python timing.py --prep prep.pt --out OUT        -> OUT/timing.json, OUT/fig_timing.png"""
import argparse, json, os, re, subprocess, time
import numpy as np, torch
p = argparse.ArgumentParser(); p.add_argument("--prep", default="prep.pt"); p.add_argument("--out", default="out"); p.add_argument("--n_source", type=int, default=200); p.add_argument("--hist", default="1e6,1e7,2e7,5e7,1e8,2e8,5e8,1e9,2e9")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True); dev = "cuda"; E = np.arange(0.5, 150, 1.0)
from ct_laboratory.pipeline.static_ring import RING, ring_views
from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, MCGPU
import ct_laboratory.physics.xray.scatter.monte_carlo.mcgpu as mm
d = torch.load(a.prep, weights_only=False); hu = d["hu"].to(dev); lab = None if d["lab"] is None else d["lab"].to(dev).long(); nx, ny, nz = hu.shape; v = d["vox"]
tissue = TissueModel(E); k, rho = tissue.classify(hu, lab, d["names"]); M = torch.diag(torch.tensor([v, v, v])); b = torch.tensor([-(nx - 1) / 2 * v, -(ny - 1) / 2 * v, -(nz - 1) / 2 * v]); views, pairs = ring_views(a.n_source, RING, dev)
spec = np.exp(-0.5 * ((E - 60) / 20) ** 2) * (E < 120) * (E > 15); mc = MCGPU(work=os.path.join(a.out, "mc")); T = {}
def wrap(obj, name, key):
    f = getattr(obj, name)
    def g(*x, **kw): t = time.time(); r = f(*x, **kw); T[key] = T.get(key, 0.0) + time.time() - t; return r
    setattr(obj, name, g)
wrap(mc, "write_phantom", "write_phantom"); wrap(mc, "write_spectrum", "write_inputs"); wrap(mc, "_write_inputs", "write_inputs"); wrap(mc, "accepted_solid_angle", "solid_angle"); wrap(mm.subprocess, "run", "mcgpu_process"); wrap(mm, "ring_panels", "geometry_tables")
rows = []
for h in [float(x) for x in a.hist.split(",")]:
    for rep in range(2):
        T.clear(); t = time.time(); L = mc.run(k, rho, M, b, views, pairs, E, spec, histories=h, seed=1 + rep, tag="t", keep_tally=False); torch.cuda.synchronize(); wall = time.time() - t
        log = open(os.path.join(a.out, "mc", "t", "log.txt")).read(); tr = float(re.search(r"Monte Carlo transport only:\s*([\d.]+)", log).group(1)); ex = float(re.search(r"Execution time including[^:]*:\s*([\d.]+)", log).group(1))
        r = dict(histories=h, rep=rep, wall=wall, transport=tr, mcgpu_other=ex - tr, process_launch_and_log_write=T["mcgpu_process"] - ex, write_phantom=T["write_phantom"], solid_angle=T.get("solid_angle", 0.0), other_inputs=T.get("write_inputs", 0) + T.get("geometry_tables", 0),
                 records=int(L["written"]), detected=int(L["detected"]), weight=L["weight"], log_mb=os.path.getsize(os.path.join(a.out, "mc", "t", "hist.bin")) / 1e6)
        r["read_log_and_tensors"] = wall - sum(r[q] for q in ("transport", "mcgpu_other", "process_launch_and_log_write", "write_phantom", "solid_angle", "other_inputs")); rows.append(r); print({q: (round(x, 2) if isinstance(x, float) else x) for q, x in r.items()}, flush=True); del L; torch.cuda.empty_cache()
json.dump(dict(gpu=torch.cuda.get_device_name(0), rows=rows), open(os.path.join(a.out, "timing.json"), "w"), indent=1)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = [r for r in rows if r["rep"] == 1]; x = np.array([r["histories"] for r in R]); parts = [("transport", "photon transport (GPU)", "#FD4497"), ("process_launch_and_log_write", "MC-GPU start-up and writing the photon log", "#3B6FB6"), ("read_log_and_tensors", "reading the photon log into tensors", "#2A9D8F"), ("write_phantom", "writing the voxel phantom (gzip)", "#59606A"), ("solid_angle", "accepted solid angle of each source", "#8E7CC3"), ("mcgpu_other", "MC-GPU initialisation", "#C9A227"), ("other_inputs", "other input files", "#9AA1AB")]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6)); fig.subplots_adjust(left=0.07, right=0.985, top=0.86, bottom=0.13, wspace=0.22); bot = np.zeros(len(x)); xi = np.arange(len(x))
for key, name, c in parts: y = np.array([r[key] for r in R]); ax[0].bar(xi, y, bottom=bot, color=c, label=name, width=0.7); bot += y
ax[0].set_xticks(xi); ax[0].set_xticklabels([f"{q:.0e}".replace("e+0", "e") for q in x]); ax[0].set_xlabel("histories per rotation"); ax[0].set_ylabel("seconds per rotation"); ax[0].legend(fontsize=7.5, frameon=False, loc="upper left"); ax[0].set_title("a  Where the time goes", loc="left", fontweight="bold")
ax[1].loglog(x, [r["wall"] for r in R], "o-", color="#59606A", label="total"); ax[1].loglog(x, [r["transport"] for r in R], "o-", color="#FD4497", label="photon transport only"); ax[1].loglog(x, [r["records"] / 1e6 for r in R], "s--", color="#3B6FB6", label="photon log records (millions)")
ax[1].set_xlabel("histories per rotation"); ax[1].set_ylabel("seconds  |  millions of records"); ax[1].legend(fontsize=8, frameon=False); ax[1].grid(True, which="both", alpha=0.25); ax[1].set_title("b  Total, transport and log size", loc="left", fontweight="bold")
fig.suptitle(f"One Monte Carlo scatter run, one rotation, {a.n_source} sources ({torch.cuda.get_device_name(0)})", x=0.07, ha="left", fontsize=10.5); fig.savefig(os.path.join(a.out, "fig_timing.png"), dpi=160); print("done")
