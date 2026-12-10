"""Figures of the Monte Carlo scatter demonstration (reads sim.pt / grad.pt written by demo.py)."""
import json, os, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "/app/out/scatter_demo"
INK, CAP, GRID = "#1E1E1E", "#6F747A", "#E5EAF0"
COL = dict(ref="#59606A", low="#FD4497", const="#D16103", frac="#2F81E6", prim="#5842D2", raw="#B8B2E4")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": GRID,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})
d = torch.load(os.path.join(out, "sim.pt"), weights_only=False); J = json.load(open(os.path.join(out, "sim.json"))); nu, nv = d["prim"].shape[1:]; slot, src, flip = d["slot"], d["src"], d["flip"]; ns = int(src.max()) + 1; nj = int(slot.max()) + 1


def arc(K, s):
    """[n_view, n_u, n_v] -> [n_v, slot * n_u] image of source s"""
    K = torch.where(flip[:, None, None], K.flip(1), K); A = torch.zeros(nj, nu, nv); m = src == s; A[slot[m]] = K[m]; return A.reshape(nj * nu, nv).T.numpy()


# ---------------- figure 1: scatter field of one source
s0 = 0; items = [("primary (photons per pixel, log scale)", d["prim"], "log"), ("Monte Carlo reference, %.0e histories" % J["args"]["high"], d["ref_field"], "lin"),
                 ("Monte Carlo low count, %.0e histories: raw log (%.2f photons per pixel)" % (J["args"]["low"], J["counts_per_pixel_low"]), d["raw_low"], "lin"),
                 ("Monte Carlo low count + smoothness prior", d["low_cv"], "lin"), ("constant scatter", d["const"], "lin"), ("constant scatter fraction", d["frac"], "lin")]
vmax = float(np.percentile(arc(d["ref_field"], s0), 99.5)) * 1.15
fig = plt.figure(figsize=(11, 9.2)); gs = fig.add_gridspec(len(items) + 2, 1, height_ratios=[1] * len(items) + [0.25, 3.4], hspace=0.75)
for i, (name, K, mode) in enumerate(items):
    ax = fig.add_subplot(gs[i]); img = arc(K, s0); ax.set_facecolor("black")
    im = ax.imshow(np.log10(np.maximum(img, 1.0)) if mode == "log" else img, cmap="gray" if mode == "log" else "magma", vmin=None if mode == "log" else 0, vmax=None if mode == "log" else vmax, aspect="auto", interpolation="nearest")
    ax.set_title(name, fontsize=9, loc="left", pad=3); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.012, pad=0.01); cb.ax.tick_params(labelsize=7); cb.set_label("log10" if mode == "log" else "photons", fontsize=7)
ax = fig.add_subplot(gs[-1]); x = (np.arange(nj * nu) + 0.5) / nu
for key, name, K, ls in (("ref", "Monte Carlo reference", d["ref_field"], "-"), ("low", "low count + smoothness prior", d["low_cv"], "--"), ("const", "constant scatter", d["const"], "-."), ("frac", "constant scatter fraction", d["frac"], ":")):
    ax.plot(x, arc(K, s0).mean(0), ls, color=COL[key], lw=1.8, label=name)
ax.plot(x, arc(d["raw_low"], s0).mean(0), color=COL["raw"], lw=0.5, alpha=0.9, label="low count, raw (row mean)", zorder=0)
ax.set_xlabel("detector module along the lit arc (source %d of %d)" % (s0, ns)); ax.set_ylabel("scattered photons per pixel"); ax.set_ylim(0, vmax * 1.6); ax.set_xlim(0, nj); ax.legend(frameon=False, ncol=5, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0))
fig.suptitle("Scatter field of one source on its %d lit modules (%d x %d pixels each); %s, %d sources, %g kVp" % (nj, nu, nv, J["args"]["case"], ns, J["args"]["kvp"]), fontsize=10, y=0.925)
fig.savefig(os.path.join(out, "fig_scatter_field.png")); plt.close(fig)

# ---------------- figure 2: what each model does to the data
fig, axs = plt.subplots(1, 3, figsize=(13, 4.3), gridspec_kw=dict(wspace=0.32, width_ratios=[1.25, 1, 1]))
ax = axs[0]; ys = d["ys"]; lt = -torch.log(ys["mc_ref"])
for key, name, ls in (("primary", "no scatter", "-"), ("fraction", "constant scatter fraction", ":"), ("constant", "constant scatter", "-."), ("mc_low", "MC low count + prior", "--")):
    ax.plot(x, arc(-torch.log(ys[key]) - lt, s0).mean(0), ls, color=COL[dict(primary="prim", fraction="frac", constant="const", mc_low="low")[key]], lw=1.6, label=name)
ax.axhline(0, color=COL["ref"], lw=1.0); ax.set_xlabel("detector module along the lit arc"); ax.set_ylabel("line integral error vs MC reference"); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17)); ax.set_title("Error of the log signal, one source (row mean)", fontsize=9, loc="left")
ax = axs[1]; R = J["line_integral_rmse_vs_reference"]; keys = [("primary", "no\nscatter", "prim"), ("fraction", "constant\nfraction", "frac"), ("constant", "constant\nscatter", "const"), ("mc_low", "MC low count\n+ prior", "low")]
ax.bar(range(4), [R[k] for k, _, _ in keys], color=[COL[c] for _, _, c in keys], width=0.65); ax.set_xticks(range(4)); ax.set_xticklabels([n for _, n, _ in keys], fontsize=7); ax.set_yscale("log"); ax.set_ylabel("RMS line integral error (all rays)")
for i, (k, _, _) in enumerate(keys): ax.text(i, R[k] * 1.08, "%.3f" % R[k], ha="center", fontsize=8)
ax.set_title("All sources, all pixels", fontsize=9, loc="left"); ax.grid(axis="x", visible=False)
ax = axs[2]; E = d["E"]; n = lambda v: np.asarray(v) / np.asarray(v).sum()
ax.plot(E, n(d["spec_air"]), "-", color=COL["prim"], lw=1.4, label="primary in air"); ax.plot(E, n(d["spec_prim"]), "-.", color=COL["const"], lw=1.4, label="primary behind patient (mean)")
ax.plot(E, n(d["shape_ref"].mean(0)), "-", color=COL["ref"], lw=1.6, label="scatter, MC reference"); ax.plot(E, n(d["shape_low"].mean(0)), "--", color=COL["low"], lw=1.4, label="scatter, MC low count")
ax.set_xlim(10, 125); ax.set_xlabel("photon energy (keV)"); ax.set_ylabel("normalised spectrum"); ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.17)); ax.set_title("Spectra at the detector", fontsize=9, loc="left")
fig.savefig(os.path.join(out, "fig_scatter_effect.png")); plt.close(fig)

# ---------------- figure 3: logged photon paths
P = d["paths"]; hu = d["hu"].numpy(); v = float(d["M"][0, 0]); b = d["b"].numpy(); nx, ny, nz = hu.shape; S = d["S"].numpy(); ext_xy = [b[0] - v / 2, b[0] + (nx - .5) * v, b[1] - v / 2, b[1] + (ny - .5) * v]; kz = int(round(-b[2] / v))
fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), gridspec_kw=dict(wspace=0.02)); fig.patch.set_facecolor("black")
sel = torch.nonzero((P["src"] == s0) & (P["nsc"] <= 8) & (P["view"] >= 0))[:, 0][:350]; cols = {1: "#52DAF2", 2: "#FFDB6D", 3: "#FD4497"}
for ax, (i0, i1, lab) in zip(axs, ((0, 1, "axial (through the detector plane)"), (0, 2, "coronal"))):
    ax.set_facecolor("black")
    if i1 == 1: ax.imshow(hu[:, :, kz].T, cmap="gray", vmin=-1000, vmax=400, extent=ext_xy, origin="lower")
    else: ax.imshow(hu[:, ny // 2, :].T, cmap="gray", vmin=-1000, vmax=400, extent=[ext_xy[0], ext_xy[1], b[2] - v / 2, b[2] + (nz - .5) * v], origin="lower")
    for r in sel.tolist():
        n_sc = int(P["nsc"][r]); pts = np.concatenate([S[int(P["src"][r])][None], P["vert"][r, :n_sc].numpy(), P["hit"][r].numpy()[None]]); c = cols[min(n_sc, 3)]
        ax.plot(pts[:, i0], pts[:, i1], "-", color=c, lw=0.35, alpha=0.55); ax.plot(pts[1:-1, i0], pts[1:-1, i1], ".", color=c, ms=1.6, alpha=0.9)
    th = np.linspace(0, 2 * np.pi, 400)
    if i1 == 1: ax.plot(400 * np.cos(th), 400 * np.sin(th), color="#6F747A", lw=0.8); ax.plot(S[s0, 0], S[s0, 1], "*", color="white", ms=9); ax.set_xlim(-520, 520); ax.set_ylim(-520, 520)
    else: ax.plot([-400, -400], [-16, 16], color="#6F747A", lw=2); ax.plot([400, 400], [-16, 16], color="#6F747A", lw=2); ax.set_xlim(-520, 520); ax.set_ylim(-190, 190)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_title(lab, color="white", fontsize=10)
    for sp in ax.spines.values(): sp.set_visible(False)
axs[0].plot([], [], "-", color=cols[1], label="1 scatter event"); axs[0].plot([], [], "-", color=cols[2], label="2"); axs[0].plot([], [], "-", color=cols[3], label="3 or more"); leg = axs[0].legend(frameon=False, fontsize=8, loc="lower left", labelcolor="white")
fig.suptitle("Logged paths of scattered photons that reached the lit detector modules (one source, %d of the paths)" % len(sel), color="white", fontsize=10, y=0.93)
fig.savefig(os.path.join(out, "fig_photon_paths.png"), facecolor="black"); plt.close(fig)

# ---------------- figure 4: gradient
if os.path.exists(os.path.join(out, "grad.pt")):
    g = torch.load(os.path.join(out, "grad.pt"), weights_only=False); Jg = json.load(open(os.path.join(out, "grad.json"))); G = (g["gsum"] * g["rho"]).numpy() / Jg["L0"]; hu = g["hu"].numpy(); nx, ny, nz = hu.shape; v = g["vox"]; kz = nz // 2
    fig = plt.figure(figsize=(15, 4.4)); gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 0.22, 1.25, 0.95, 1.3], wspace=0.08); lim = float(np.percentile(np.abs(G), 99.9))
    for i, (img, bg, name) in enumerate(((G[:, :, kz].T, hu[:, :, kz].T, "axial, detector plane"), (G[:, ny // 2, :].T, hu[:, ny // 2, :].T, "coronal"))):
        ax = fig.add_subplot(gs[i]); ax.imshow(bg, cmap="gray", vmin=-1000, vmax=400, origin="lower"); im = ax.imshow(img, cmap="PuOr_r", vmin=-lim, vmax=lim, origin="lower", alpha=0.8); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_title(name, fontsize=9)
        for sp in ax.spines.values(): sp.set_visible(False)
    cb = fig.colorbar(im, ax=fig.axes, fraction=0.025, pad=0.02, location="left"); cb.set_label("d ln(detected scatter) / d ln(density), per voxel", fontsize=8); cb.ax.tick_params(labelsize=7)
    ax = fig.add_subplot(gs[3]); zprof = G.sum((0, 1)); ax.plot((np.arange(nz) - (nz - 1) / 2) * v, zprof, color=COL["low"], lw=1.6); ax.axhline(0, color=COL["ref"], lw=0.8); ax.axvspan(-8.9, 8.9, color=GRID, zorder=0)
    ax.set_xlabel("z (mm); shaded = primary beam"); ax.set_ylabel("sensitivity summed over the slice"); ax.set_title("Sensitivity along z", fontsize=9, loc="left")
    ax = fig.add_subplot(gs[5]); rows = Jg["rows"]; yy = np.arange(len(rows))[::-1]
    ax.errorbar([r["fd"] for r in rows], yy + 0.13, xerr=[2 * r["fd_se"] for r in rows], fmt="s", color=COL["ref"], ms=5, capsize=2, label="finite difference (%d%% density change)" % (100 * Jg["eps"]))
    ax.errorbar([r["score"] for r in rows], yy - 0.13, xerr=[2 * r["score_se"] for r in rows], fmt="o", color=COL["low"], ms=5, capsize=2, label="path-score gradient (one forward run)")
    ax.set_yticks(yy); ax.set_yticklabels([r["mask"].replace(" of the detector plane", "\nof the detector plane").replace(" from the plane", "\nfrom the plane") for r in rows], fontsize=7.5); ax.axvline(0, color=INK, lw=0.6)
    ax.set_xlabel("d ln(detected scatter) / d ln(density of region)"); ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.3, 1.0)); ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(out, "fig_gradient.png")); plt.close(fig)
print("figures written to", out)
