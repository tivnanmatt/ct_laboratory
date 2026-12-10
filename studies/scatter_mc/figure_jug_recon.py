"""python figure_jug_recon.py <dir with jug_recon.pt>"""
import sys, os, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]; r = torch.load(os.path.join(d, "jug_recon.pt"), weights_only=False); im, c, vox, met = r["im"], r["c"], r["vox"], r["out"]["metrics"]; inn = r["inn"].numpy(); const = r["out"]["constant"]
N = [("sim_poly", "SIMULATED water jug\nno scatter correction", "#5B3FA0", ":"), ("sim_poly_mc", "SIMULATED water jug\n+ MC scatter correction", "#E0218A", ":"), ("linear", "MEASURED: linear\n(no corrections)", "#8C564B", "-"), ("poly", "MEASURED: polyenergetic\nno scatter correction", "#1F77B4", "--"), ("poly_mc", "MEASURED: polyenergetic\n+ MC scatter correction", "#E08A00", "-"), ("poly_mc_c", f"MEASURED: + MC scatter\n+ constant {100 * const:.0f}% of air (test)", "#3A3A3A", "-.")]
ii = np.argwhere(inn); lo, hi = ii.min(0) - 14, ii.max(0) + 15; lo = np.maximum(lo, 0); S = {n: 1000 * (im[n][:, :, c - 2:c + 3].mean(-1).numpy() - 1) for n, *_ in N}; row = int(ii.mean(0)[1]); x = (np.arange(256) - 128) * vox
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); fig = plt.figure(figsize=(20, 11.5)); gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 0.8], hspace=0.28, wspace=0.08, left=0.07, right=0.91, top=0.89, bottom=0.06)
for j, (n, t, *_) in enumerate(N):
    for i in (0, 1):
        a = fig.add_subplot(gs[i, j]); s = S[n] - (met[n]["mean"] if i else 0); h = a.imshow(s[lo[0]:hi[0], lo[1]:hi[1]].T, cmap="gray", vmin=(-150 if i else -700), vmax=(150 if i else 300), interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); [q.set_visible(False) for q in a.spines.values()]
        a.set_title(t if i == 0 else f"edge minus centre {met[n]['edge_minus_centre']:+.0f} HU", fontsize=10)
        if i == 0: a.set_xlabel(f"mean water {met[n]['mean']:+.0f} HU (truth 0)")
        if j == 0: a.set_ylabel("same window, -700 to 300 HU" if i == 0 else "own mean subtracted, ±150 HU")
        if j == 5: p = a.get_position(); cb = fig.colorbar(h, cax=fig.add_axes([0.925, p.y0, 0.012, p.height])); cb.set_label("HU")
a = fig.add_subplot(gs[2, :])
for n, t, col, ls in N: a.plot(x, S[n][:, row - 2:row + 3].mean(1), color=col, ls=ls, lw=1.7, label=t.replace("\n", " "))
a.axhline(0, color="k", lw=0.8, ls=":"); a.set_xlim(x[lo[0]], x[hi[0] - 1]); a.set_ylim(-1050, 650); a.set_xlabel("x (mm), row through the middle of the jug"); a.set_ylabel("HU"); a.legend(frameon=False, ncol=3, loc="upper center", fontsize=9)
fig.suptitle("Water jug 10-29 on the calibrated ring: 12 rotations, 2.3 mm pixels, 14 mm slab, nominal 120 kVp spectrum", fontsize=12, y=0.965); fig.savefig(os.path.join(d, "fig_jug_recon.png"), dpi=130); print("ok")
