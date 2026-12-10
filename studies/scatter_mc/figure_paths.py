"""Photon trajectories by order, one figure each (primary, 1, 2, 3, 4+ scatter events) and one with all of them at their true ratio.
Reads sim.pt (logged scattered paths; primaries are drawn as straight rays sampled in proportion to the primary photons per pixel)."""
import os, sys, numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
out = sys.argv[1] if len(sys.argv) > 1 else "/app/out/scatter_demo"; s0 = 0; rng = np.random.default_rng(0)
d = torch.load(os.path.join(out, "sim.pt"), weights_only=False, map_location="cpu"); P = d["paths"]; hu = d["hu"].numpy(); v = float(d["M"][0, 0]); b = d["b"].numpy(); nx, ny, nz = hu.shape; S = d["S"].numpy()
views = d["views"].numpy(); pairs = d["pairs"].numpy(); prim = d["prim"].numpy(); nu, nv = prim.shape[1:]; kz = int(round(-b[2] / v)); ext = [b[0] - v / 2, b[0] + (nx - .5) * v, b[1] - v / 2, b[1] + (ny - .5) * v]
COL = {"primary": "#D9DDE2", 1: "#52DAF2", 2: "#FFDB6D", 3: "#FF8A3D", 4: "#FD4497"}; NAME = {"primary": "primary (no interaction)", 1: "1st-order scatter", 2: "2nd-order scatter", 3: "3rd-order scatter", 4: "4th and higher order scatter"}

def primary_paths(n):
    vi = np.nonzero(pairs[:, 0] == s0)[0]; w = prim[vi].reshape(-1).astype(np.float64); pick = rng.choice(len(w), n, p=w / w.sum()); a, r = np.divmod(pick, nu * nv); iu, iv = np.divmod(r, nv); V = views[vi[a]]
    hit = V[:, 3:6] + ((iu + rng.random(n) - nu / 2) * V[:, 15])[:, None] * V[:, 6:9] + ((iv + rng.random(n) - nv / 2) * V[:, 16])[:, None] * V[:, 9:12]
    return [np.stack([S[s0], h]) for h in hit]

lit = (P["src"] == s0) & (P["view"] >= 0) & (P["nsc"] <= 8); nsc = P["nsc"].numpy()
def scatter_paths(order, n):
    m = lit.numpy() & ((nsc == order) if order < 4 else (nsc >= 4)); idx = np.nonzero(m)[0]; idx = idx[:n] if n is not None else idx
    return [np.concatenate([S[s0][None], P["vert"][r, :nsc[r]].numpy(), P["hit"][r].numpy()[None]]) for r in idx]
frac = {o: float((lit.numpy() & ((nsc == o) if o < 4 else (nsc >= 4))).sum()) for o in (1, 2, 3, 4)}; tot = sum(frac.values()); frac = {o: f / tot for o, f in frac.items()}
vi = np.nonzero(pairs[:, 0] == s0)[0]; spr = float(d["ref_field"].numpy()[vi].sum() / prim[vi].sum())                      # scattered / primary photons on the lit modules of this source

def draw(groups, title, fname, note=""):
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw=dict(wspace=0.02, width_ratios=[1, 1])); fig.patch.set_facecolor("black")
    for ax, (i0, i1, lab) in zip(axs, ((0, 1, "axial view (detector plane)"), (0, 2, "side view (z stretched 2.5x)"))):
        ax.set_facecolor("black")
        if i1 == 1: ax.imshow(hu[:, :, kz].T, cmap="gray", vmin=-1000, vmax=400, extent=ext, origin="lower", alpha=0.75)
        else: ax.imshow(hu[:, ny // 2, :].T, cmap="gray", vmin=-1000, vmax=400, extent=[ext[0], ext[1], b[2] - v / 2, b[2] + (nz - .5) * v], origin="lower", alpha=0.75, aspect="auto")
        for key, paths, lw, al in groups:
            for pts in paths:
                ax.plot(pts[:, i0], pts[:, i1], "-", color=COL[key], lw=lw, alpha=al, solid_capstyle="round")
                if len(pts) > 2: ax.plot(pts[1:-1, i0], pts[1:-1, i1], "o", color=COL[key], ms=1.8, alpha=0.95, mec="none")
        th = np.linspace(0, 2 * np.pi, 400)
        if i1 == 1: ax.plot(400 * np.cos(th), 400 * np.sin(th), color="#6F747A", lw=0.8); ax.plot(S[s0, 0], S[s0, 1], "*", color="white", ms=10); ax.set_xlim(-520, 520); ax.set_ylim(-520, 520); ax.set_aspect("equal")
        else: ax.plot([-400, -400], [-16, 16], color="#9AA0A6", lw=3); ax.plot(S[s0, 0], 0, "*", color="white", ms=10); ax.set_xlim(-520, 520); ax.set_ylim(-190, 190); ax.set_aspect(2.5)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False); ax.set_title(lab, color="#C9CED4", fontsize=9); [sp.set_visible(False) for sp in ax.spines.values()]
    hs = [plt.Line2D([], [], color=COL[k], lw=2, label=f"{NAME[k]}: {len(p)} paths") for k, p, _, _ in groups]; fig.legend(handles=hs, frameon=False, fontsize=9, loc="lower center", ncol=min(5, len(hs)), labelcolor="white", bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(title + ("\n" + note if note else ""), color="white", fontsize=11, y=0.97); fig.savefig(os.path.join(out, fname), facecolor="black", dpi=200, bbox_inches="tight"); plt.close(fig); print(fname)

N = 300
draw([("primary", primary_paths(N), 0.3, 0.5)], "Primary photons: straight from the source to the lit detector modules", "paths_0_primary.png", "sampled in proportion to the primary photons per pixel")
for o in (1, 2, 3, 4):
    draw([(o, scatter_paths(o, N), 0.4, 0.6)], f"{NAME[o]}: logged Monte Carlo paths that reached the lit modules", f"paths_{o}_order.png", f"{100 * frac[o]:.0f}% of the detected scatter of this source")
NT = 6000; n_sc = NT * spr / (1 + spr); ns = {o: int(round(n_sc * frac[o])) for o in (1, 2, 3, 4)}
draw([("primary", primary_paths(NT - sum(ns.values())), 0.2, 0.3)] + [(o, scatter_paths(o, ns[o]), 0.7, 0.95) for o in (1, 2, 3, 4)], f"All detected photons at their true ratio: {NT} paths, scatter / primary = {100 * spr:.1f}%", "paths_5_true_ratio.png")
draw([(o, scatter_paths(o, int(round(600 * frac[o]))), 0.4, 0.6) for o in (1, 2, 3, 4)], "Scattered photons only, orders at their true ratio (600 paths)", "paths_6_scatter_true_ratio.png")
