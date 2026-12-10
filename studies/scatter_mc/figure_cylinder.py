"""Figure for cylinder.py: central slice of every reconstruction, horizontal profiles, cupping / density table.   python figure_cylinder.py <out>"""
import sys, os, json, numpy as np, torch, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

out = sys.argv[1]; d = torch.load(os.path.join(out, "recon.pt"), weights_only=False); imgs, m, v, diam = d["imgs"], d["out"]["metrics"], d["vox"], d["diam"]
CHAR, GRID = "#3d3d3d", "#e6e6e6"
order = [k for k in ("linear", "mono", "poly", "poly_mc", "poly_true") if k in imgs]
title = {"linear": "linear (log, mono 1 / mm)", "mono": "nonlinear monoenergetic", "poly": "nonlinear polyenergetic", "poly_mc": "polyenergetic + MC scatter\n(low count, estimated in the loop)", "poly_true": "polyenergetic + true scatter\n(best case)"}
col = {"linear": "#8c564b", "mono": "#e377c2", "poly": "#1f77b4", "poly_mc": "#ff7f0e", "poly_true": CHAR}
nz = next(iter(imgs.values())).shape[2]; zc = slice(nz // 2 - 1, nz // 2 + 1)
fig = plt.figure(figsize=(3.0 * len(order), 7.6)); gs = fig.add_gridspec(2, len(order), height_ratios=[1, 0.9], hspace=0.35, wspace=0.08)
n = next(iter(imgs.values())).shape[0]; ext = [-(n / 2) * v, (n / 2) * v] * 2
for i, k in enumerate(order):
    ax = fig.add_subplot(gs[0, i]); im = ax.imshow(imgs[k][:, :, zc].mean(-1).T.numpy(), cmap="gray", vmin=0.8, vmax=1.1, extent=ext, origin="lower")
    ax.set_title(title[k], fontsize=9); ax.set_xticks([]); ax.set_yticks([]); r = diam / 2 * 1.05; ax.set_xlim(-r, r); ax.set_ylim(-r, r)
    mm = m[k]; ax.text(0.03, 0.03, f"centre {mm['hu_centre']:+.0f} HU\nedge {mm['hu_edge']:+.0f} HU\ncupping {mm['cupping_pct']:.1f}%", transform=ax.transAxes, fontsize=8, color="white", va="bottom")
cax = fig.add_axes([0.92, 0.56, 0.01, 0.3]); fig.colorbar(im, cax=cax).set_label("density (g/cm$^3$), truth 1.0", fontsize=8)
ax = fig.add_subplot(gs[1, : max(2, len(order) - 2)]); x = (np.arange(n) - (n - 1) / 2) * v
for k in order:
    prof = imgs[k][:, n // 2 - 1: n // 2 + 1, zc].mean((1, 2)).numpy(); ax.plot(x, prof, color=col[k], lw=1.6, ls="--" if k == "poly_true" else "-", label=title[k].split("\n")[0])
ax.axhline(1.0, color=CHAR, lw=0.8, ls=":"); ax.set_xlim(-diam / 2 * 1.1, diam / 2 * 1.1); ax.set_ylim(0.6, 1.15); ax.set_xlabel("x (mm), central row"); ax.set_ylabel("density (g/cm$^3$)")
ax.grid(color=GRID); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2)
h = d["out"].get("poly_mc_history")
if h:
    ax = fig.add_subplot(gs[1, len(order) - 2:]); o = [r["outer"] + 1 for r in h]
    ax.plot(o, [100 * r["scatter_rel_rms"] for r in h], "o-", color=col["poly_mc"], label="scatter estimate: rms error vs truth (%)")
    ax.plot(o, [100 * abs(1 - r["scatter_mean_ratio"]) for r in h], "s--", color=CHAR, label="|1 - estimated / true total scatter| (%)")
    ax.set_xlabel("outer iteration (MC run on the current image)"); ax.set_ylabel("%"); ax.grid(color=GRID); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8); ax.set_xticks(o)
a = d["out"]["args"]
fig.suptitle(f"Uniform cylinder {diam:.0f} mm, {a['n_source']} sources, {a['kvp']:.0f} kVp: data = exact polyenergetic primary + MC scatter ({a['high']:.0e} histories); "
             f"reconstruction MC {a['low']:.0e} histories", fontsize=10)
fig.savefig(os.path.join(out, "fig_cylinder.png"), dpi=150, bbox_inches="tight"); print("ok")
