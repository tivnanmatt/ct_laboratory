"""Figure for jug_model.py.   python figure_jug.py <out>"""
import sys, os, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

out = sys.argv[1]; d = torch.load(os.path.join(out, "jug_model.pt"), weights_only=False); k = d["keep"]; res = d["res"]
CHAR, GRID = "#3d3d3d", "#e6e6e6"; COL = {"N": "#1f77b4", "N+S": "#1f77b4", "P": "#ff7f0e", "P+S": "#ff7f0e"}; LS = {"N": "--", "N+S": "-", "P": "--", "P+S": "-"}
LAB = {"N": "nominal spectrum, primary only", "N+S": "nominal spectrum + MC scatter", "P": "pipeline-fit spectrum, primary only", "P+S": "pipeline-fit spectrum + MC scatter"}
lm, Lw, Lo, w = k["lm"].numpy(), k["Lw"].numpy(), k["Lo"].numpy(), k["w"].numpy(); m = w & (Lo < 2.0)                      # rays through water (no table)
edges = np.arange(0, 330, 10.0); c = 0.5 * (edges[1:] + edges[:-1]); idx = np.digitize(Lw[m], edges) - 1; ok = (idx >= 0) & (idx < len(c))
def med(x): return np.array([np.median(x[ok][idx[ok] == i]) if (idx[ok] == i).sum() > 50 else np.nan for i in range(len(c))])
fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
a = ax[0]; a.plot(c, med(lm[m]), "o", color=CHAR, ms=4, label="measured")
for n in ("N", "N+S", "P", "P+S"): a.plot(c, med(k["l_" + n].numpy()[m]), LS[n], color=COL[n], lw=1.6, label=LAB[n])
a.set_xlabel("water path length (mm)"); a.set_ylabel("line integral  -ln(I / I$_{air}$)"); a.set_title(f"rotation {d['save_rot']}: measured vs model (median per 10 mm)", fontsize=10)
a = ax[1]
for n in ("N", "N+S", "P", "P+S"): a.plot(c, 100 * (med(np.exp(-lm[m])) - med(np.exp(-k["l_" + n].numpy()[m]))), LS[n], color=COL[n], lw=1.6, label=LAB[n])
a.axhline(0, color=CHAR, lw=0.8); a.set_xlabel("water path length (mm)"); a.set_ylabel("measured - model signal (% of air)")
a.set_title("signal the model is missing", fontsize=10)
a = ax[2]; sid = d["view_source"].numpy(); vm = d["view_module"].numpy(); nu, nv = d["n_u"], d["n_v"]
Lw3 = Lw.reshape(-1, nu, nv); best = np.argmax([Lw3[sid == s].max() if (sid == s).any() else 0 for s in np.unique(sid)]); s = np.unique(sid)[best]; vv = np.nonzero(sid == s)[0]
vv = vv[np.argsort(vm[vv])]; row = nv // 2
prof = lambda x: x.reshape(-1, nu, nv)[vv][:, :, row].reshape(-1)
xs = np.arange(len(vv) * nu); a.plot(xs, prof(lm), color=CHAR, lw=1.2, label="measured")
for n in ("P", "P+S"): a.plot(xs, prof(k["l_" + n].numpy()), LS[n], color=COL[n], lw=1.4, label=LAB[n])
a.set_xlabel(f"detector column along the arc (source {s}, middle row)"); a.set_ylabel("line integral"); a.set_title("one source, all its lit modules", fontsize=10)
for a in ax: a.grid(color=GRID); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=8); ax[2].legend(frameon=False, fontsize=8)
fig.suptitle("Water jug 10-29 (120 kV): ct_laboratory forward model on the calibrated ring vs measured data. Not in the model: off-focal radiation, room scatter, detector effects", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(out, "fig_jug_model.png"), dpi=150, bbox_inches="tight"); print("ok")
