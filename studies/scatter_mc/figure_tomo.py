"""Scatter tomography result (reads tomo.pt from `demo.py tomo`)."""
import os, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else "/app/out/scatter_demo"; d = torch.load(os.path.join(out, "tomo.pt"), weights_only=False, map_location="cpu")
INK, GRID = "#1E1E1E", "#E5EAF0"; plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "figure.dpi": 200, "savefig.bbox": "tight"})
truth, body, snaps, lg = d["truth"].numpy(), d["body"].numpy(), d["snaps"], d["log"]; its = sorted(snaps); pick = [its[0]] + [its[min(range(len(its)), key=lambda j: abs(its[j] - f * its[-1]))] for f in (0.1, 0.33, 1.0)]
show = lambda img: np.where(body, img, truth).T; fig = plt.figure(figsize=(14, 6.6)); gs = fig.add_gridspec(2, 5, height_ratios=[1.25, 1], hspace=0.3, wspace=0.06)
panels = [("truth (slab mean)", truth)] + [("start: uniform soft tissue" if i == 0 else f"iteration {i}", snaps[i].numpy()) for i in pick]
for j, (name, img) in enumerate(panels):
    ax = fig.add_subplot(gs[0, j]); ax.set_facecolor("black"); im = ax.imshow(show(img), cmap="gray", vmin=0, vmax=1.4, origin="lower"); ax.set_title(name, fontsize=9); ax.set_xticks([]); ax.set_yticks([]); [sp.set_visible(False) for sp in ax.spines.values()]
cb = fig.colorbar(im, ax=fig.axes, fraction=0.012, pad=0.01); cb.set_label("density (g/cm$^3$)", fontsize=8)
ax = fig.add_subplot(gs[1, 0:2]); it = [r["it"] for r in lg]; ax.plot(it, [r["rmse"] for r in lg], color="#FD4497", lw=1.6, label="RMS density error in the body"); ax.plot(it, [abs(r["bias"]) for r in lg], "--", color="#5842D2", lw=1.4, label="|mean density error|")
ax.set_xlabel("iteration"); ax.set_ylabel("g/cm$^3$"); ax.set_ylim(0, None); ax.grid(color=GRID); ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False)
ax = fig.add_subplot(gs[1, 2:4]); ls = np.array([r["loss"] for r in lg]); ax.plot(it, np.sqrt(np.maximum(ls, 1e-9)) * 100, color="#D16103", lw=1.2); ax.set_yscale("log"); ax.set_xlabel("iteration"); ax.set_ylabel("scatter residual (%)"); ax.grid(color=GRID); ax.spines[["top", "right"]].set_visible(False)
ax = fig.add_subplot(gs[1, 4]); j = truth.shape[1] // 2; x = (np.arange(truth.shape[0]) - truth.shape[0] / 2) * d["vox"]; ax.plot(x, truth[:, j], color="#59606A", lw=1.6, label="truth"); ax.plot(x, show(snaps[its[-1]].numpy()).T[:, j], "--", color="#FD4497", lw=1.4, label="scatter tomography")
ax.set_xlabel("x (mm), central row"); ax.set_ylabel("density"); ax.legend(frameon=False, fontsize=8); ax.grid(color=GRID); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle((sys.argv[2] if len(sys.argv) > 2 else "Scatter tomography") + ": slab density by gradient descent through the Monte Carlo scatter model, start = uniform soft tissue in the body outline", fontsize=10, y=0.97)
fig.savefig(os.path.join(out, "fig_scatter_tomography.png")); print("ok")
