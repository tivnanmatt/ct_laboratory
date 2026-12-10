"""Primary and scatter by order for one source (reads orders.pt from `demo.py orders`)."""
import json, os, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else "/app/out/scatter_demo"; s0 = int(sys.argv[2]) if len(sys.argv) > 2 else 0
INK, GRID = "#1E1E1E", "#E5EAF0"; COL = {"primary": "#59606A", "1": "#5842D2", "2": "#FD4497", "3": "#D16103", "4+": "#FFB000"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
d = torch.load(os.path.join(out, "orders.pt"), weights_only=False); J = json.load(open(os.path.join(out, "orders.json"))); nu, nv = d["prim"].shape[1:]; slot, src, flip = d["slot"], d["src"], d["flip"]; nj = int(slot.max()) + 1
def arc(K):
    K = torch.where(flip[:, None, None], K.flip(1), K); A = torch.zeros(nj, nu, nv); m = src == s0; A[slot[m]] = K[m]; return A.reshape(nj * nu, nv).T.numpy()
keys = ["1", "2", "3", "4+"]; names = {"1": "1st-order scatter", "2": "2nd-order scatter", "3": "3rd-order scatter", "4+": "4th and higher order scatter"}
P = arc(d["prim"]); S = {k: arc(d["o_" + k]) for k in keys}; T = sum(S.values()); sh = J["share"]
rows = [("primary", P)] + [(names[k] + "  (%.0f%% of scatter)" % (100 * sh[k]), S[k]) for k in keys] + [("all scatter", T)]
fig = plt.figure(figsize=(11.5, 15)); gs = fig.add_gridspec(len(rows) + 5, 1, height_ratios=[1] * len(rows) + [0.3, 1, 1, 0.5, 4.2], hspace=0.8)
def strip(ax, img, title, cmap, vmin, vmax, label, ticks=None):
    ax.set_facecolor("black"); im = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest"); ax.set_title(title, fontsize=9, loc="left", pad=3); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    [sp.set_visible(False) for sp in ax.spines.values()]; cb = fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01, ticks=ticks); cb.ax.tick_params(labelsize=7); cb.set_label(label, fontsize=7)
for i, (name, img) in enumerate(rows):
    strip(fig.add_subplot(gs[i]), img if i else np.log10(np.maximum(img, 1)), name + (", own scale" if i else ", log scale"), "gray" if i == 0 else "magma", None if i == 0 else 0, None if i == 0 else float(np.percentile(img, 99.8)), "log10 photons" if i == 0 else "photons")
vmax = np.log10(d["air"]); vmin = 2.0
strip(fig.add_subplot(gs[len(rows) + 1]), np.log10(np.maximum(P + T, 1)), "primary + all scatter at their true ratio (what the detector receives), log scale", "gray", vmin, vmax, "log10 photons")
strip(fig.add_subplot(gs[len(rows) + 2]), T / P, "scatter-to-primary ratio per pixel", "magma", 0, float(np.percentile(T / P, 99.5)), "scatter / primary")
ax = fig.add_subplot(gs[-1]); x = (np.arange(nj * nu) + 0.5) / nu; ax.plot(x, P.mean(0), "-", color=COL["primary"], lw=2, label="primary"); ax.plot(x, T.mean(0), "-", color=INK, lw=1.4, label="all scatter")
for k, ls in zip(keys, ("--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)))): ax.plot(x, S[k].mean(0), ls=ls, color=COL[k], lw=1.6, label=names[k])
ax.set_yscale("log"); ax.set_ylim(50, d["air"] * 2); ax.set_xlim(0, nj); ax.set_xlabel("detector module along the lit arc"); ax.set_ylabel("photons per pixel (row mean)"); ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
ax2 = ax.twinx(); ax2.plot(x, (T / P).mean(0), color="#2F81E6", lw=1.0, alpha=0.9); ax2.set_ylabel("scatter / primary (thin blue line)", color="#2F81E6"); ax2.tick_params(colors="#2F81E6"); ax2.grid(False); ax2.spines["right"].set_visible(True); ax2.set_ylim(0, None)
fig.suptitle("Primary and scatter by order, one source on its %d lit modules; %s, 120 kVp, %.0e histories\nsingle scatter: %.0f%% Compton, %.0f%% Rayleigh; scatter / primary: %.1f%% of all photons, %.1f%% for the median ray" % (nj, J["args"]["case"], J["args"]["high"], 100 * sh["1 Compton"] / sh["1"], 100 * sh["1 Rayleigh"] / sh["1"], 100 * J["spr_total"], 100 * J["spr_median_ray"]), fontsize=10, y=0.915)
fig.savefig(os.path.join(out, "fig_scatter_orders.png")); print("ok")
