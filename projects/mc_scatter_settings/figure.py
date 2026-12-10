"""Figures of the pilot (from analysis.json / analysis.pt / fbp.json / fbp.pt):   python figure.py --out OUT"""
import argparse, json, os
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--out", default="out"); a = p.parse_args()
an = json.load(open(os.path.join(a.out, "analysis.json"))); A = torch.load(os.path.join(a.out, "analysis.pt"), weights_only=False); fb = json.load(open(os.path.join(a.out, "fbp.json"))); F = torch.load(os.path.join(a.out, "fbp.pt"), weights_only=False)
INK, REF, EST, RAW, AUX, GRID = "#1E1E1E", "#59606A", "#FD4497", "#D16103", "#2F81E6", "#E5EAF0"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
H = sorted(float(h) for h in an["best"]); key = lambda h: f"{h:.0e}"

# ---------------------------------------------------------------- figure 1: how many histories, which bandwidths
fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6)); fig.subplots_adjust(left=0.06, right=0.985, top=0.93, bottom=0.08, wspace=0.27, hspace=0.36)
q = ax[0, 0]; q.loglog(H, [100 * an["best"][key(h)]["raw"][3] for h in H], "s--", color=RAW, label="no smoothing (per pixel)"); q.loglog(H, [100 * an["best"][key(h)]["best_field"][3] for h in H], "o-", color=EST, label="smoothness prior, best bandwidths")
hh = [h for h in H if "heldout_choice_error" in an["best"][key(h)]]; q.loglog(hh, [100 * an["best"][key(h)]["heldout_choice_error"][0] for h in hh], "^:", color=AUX, label="bandwidths chosen from the run itself")
q.axhline(1, color=REF, lw=0.8, ls=":"); q.set_xlabel("histories per rotation"); q.set_ylabel("error of the scatter field (% of its mean, rms)"); q.set_title("a  Scatter field error", loc="left", fontweight="bold"); q.legend(frameon=False, fontsize=7.5)
q = ax[0, 1]; q.loglog(H, [an["best"][key(h)]["best_line"][4] for h in H], "o-", color=EST, label="smoothness prior, best bandwidths"); q.loglog(H, [an["best"][key(h)]["raw"][4] for h in H], "s--", color=RAW, label="no smoothing")
q.set_xlabel("histories per rotation"); q.set_ylabel("error of the line integral (rms, rays through the body)"); q.set_title("b  Line integral error", loc="left", fontweight="bold"); q.legend(frameon=False, fontsize=7.5)
q = ax[0, 2]; hl = [h for h in H if f"low count {key(h)}" in fb]; q.loglog(hl, [fb[f"low count {key(h)}"]["rms_hu"] for h in hl], "o-", color=EST, label="low-count estimate (rms)"); q.loglog(hl, [fb[f"low count {key(h)}"]["p99_abs_hu"] for h in hl], "o:", color=EST, alpha=0.6, label="low-count estimate (99th percentile)")
for name, c, ls in (("no scatter in the model", REF, "-"), ("constant scatter (mean of the reference)", AUX, "--"), ("reference, one spectrum", RAW, "-.")): q.axhline(fb[name]["rms_hu"], color=c, ls=ls, lw=1.2, label=name + " (rms)")
q.set_xlabel("histories per rotation"); q.set_ylabel("FBP image error against the reference (HU)"); q.set_title("c  Image error, ramp FBP", loc="left", fontweight="bold"); q.set_ylim(2, 400); q.legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.62))
# bandwidth maps at 2e8 (or the nearest level)
h0 = min(H, key=lambda h: abs(np.log(h / 2e8))); rows = np.array(an["sweep"][key(h0)]); SS, SU, SV = (sorted(set(rows[:, i])) for i in range(3)); bst = an["best"][key(h0)]["best_field"]
for j, (fix, title) in enumerate(((2, f"d  Field error (%) at {h0:.0e} histories: source angle x arc"), (0, f"e  Field error (%) at {h0:.0e} histories: arc x row"))):
    q = ax[1, j]; q.grid(False)
    if fix == 2: sel = rows[rows[:, 2] == bst[2]]; X, Y, xi, yi, xl, yl = SU, SS, 1, 0, "bandwidth along the arc (pixels)", "bandwidth in source angle (degrees)"
    else: sel = rows[rows[:, 0] == bst[0]]; X, Y, xi, yi, xl, yl = SV, SU, 2, 1, "bandwidth along the rows (pixels; 1000 = constant)", "bandwidth along the arc (pixels)"
    Z = np.full((len(Y), len(X)), np.nan)
    for r in sel: Z[Y.index(r[yi]), X.index(r[xi])] = 100 * r[3]
    im = q.imshow(np.log10(Z), cmap="magma_r", aspect="auto", origin="lower"); q.set_xticks(range(len(X))); q.set_xticklabels([f"{v:g}" for v in X]); q.set_yticks(range(len(Y))); q.set_yticklabels([f"{v:g}" for v in Y]); q.set_xlabel(xl); q.set_ylabel(yl)
    for yy in range(len(Y)):
        for xx in range(len(X)): q.text(xx, yy, f"{Z[yy, xx]:.3g}", ha="center", va="center", fontsize=6.5, color="white" if np.log10(Z[yy, xx]) > np.nanmean(np.log10(Z)) else INK)
    q.set_title(title, loc="left", fontweight="bold", fontsize=8.5)
q = ax[1, 2]; q.axis("off"); t = [["histories", "source\n(deg)", "arc\n(px)", "row\n(px)", "field\n(%)", "line\nintegral", "FBP\n(HU)", "seconds"]]
for h in H:
    b = an["best"][key(h)]; f = fb.get(f"low count {key(h)}", {}); t.append([key(h), f"{b['best_field'][0]:g}", f"{b['best_field'][1]:g}", f"{b['best_field'][2]:g}", f"{100 * b['best_field'][3]:.2f}", f"{b['best_line'][4]:.4f}", f"{f.get('rms_hu', float('nan')):.1f}", f"{an['timing'].get(key(h), float('nan')):.0f}"])
tb = q.table(cellText=t[1:], colLabels=t[0], loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1.0, 1.5); [c.set_height(c.get_height() * 1.7) for (r, _), c in tb.get_celld().items() if r == 0]; q.set_title("f  Best bandwidths and errors by count", loc="left", fontweight="bold", y=1.06)
fig.suptitle(f"Monte Carlo scatter settings, one patient, one rotation, {an['n_source']} sources: scatter / primary behind the body, median {an['scatter']['spr_body_median']:.2f}, 95th percentile {an['scatter']['spr_body_p95']:.2f}", fontsize=10, x=0.06, ha="left")
fig.savefig(os.path.join(a.out, "fig_settings.png"), dpi=170); plt.close(fig)

# ---------------------------------------------------------------- figure 2: what it looks like (one source's detector arc; FBP images)
ks = [k for k in (key(2e7), key(2e8), key(2e9)) if k in A["arcs"]] or list(A["arcs"])[:3]; vmax = float(A["arc_ref"].quantile(0.995)); n = 2 + 2 * len(ks)
fig, ax = plt.subplots(n, 1, figsize=(13.5, 0.62 * n + 0.6)); fig.subplots_adjust(left=0.2, right=0.99, top=0.95, bottom=0.02, hspace=0.12)
panels = [("primary (log scale)", torch.log10(A["arc_prim"].clamp_min(1)), None)] + [(f"{k} histories, {w}", A["arcs"][k][w], vmax) for k in ks for w in ("raw", "best")] + [("pooled high count, light smoothing", A["arc_ref"], vmax)]
for q, (name, im, vm) in zip(ax, panels):
    q.imshow(im.T.numpy(), cmap="gray", aspect="auto", vmin=None if vm is None else 0, vmax=vm, interpolation="nearest"); q.set_xticks([]); q.set_yticks([]); q.grid(False); q.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=8)
fig.suptitle(f"Scatter on the 30 lit modules of one source (960 x 32 pixels): raw counts and smoothed estimates, same gray scale", fontsize=9.5, x=0.2, ha="left"); fig.savefig(os.path.join(a.out, "fig_arc.png"), dpi=170); plt.close(fig)

ref = F["reference"]; c = slice(64, 448); W = (-1350, 150); t = F["truth"]; e = F["truth_vox"] * t.shape[0] / 2; ec = F["dx"] * (c.stop - c.start) / 2; rms = lambda k: fb[k]["rms_hu"]
fig, ax = plt.subplots(2, 4, figsize=(13.2, 7.1), facecolor="black"); fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.01, wspace=0.02, hspace=0.14)
top = [("object: CT-RATE patient, 3 mm tissue model", t, (-e, e, e, -e)), ("nonlinear Poisson model (trial simulator)\nno noise, ramp FBP", F["vct"][c, c], None), ("nonlinear Poisson model\nPoisson noise at 128 mAs per rotation, ramp FBP", F["vct_noisy"][c, c], None), ("polyenergetic primary + Monte Carlo scatter\nPoisson noise at 128 mAs per rotation, ramp FBP", F["reference_noisy"][c, c], None)]
for q, (name, im, ex) in zip(ax[0], top):
    q.imshow(im.T.numpy(), cmap="gray", vmin=W[0], vmax=W[1], extent=ex or (-ec, ec, ec, -ec)); q.set_xlim(-ec, ec); q.set_ylim(ec, -ec); q.axis("off"); q.set_title(name, color="white", fontsize=8.5)
k8 = key(2e8); bot = [("polyenergetic primary + high-count scatter\nno noise, ramp FBP (reference)", ref, W), (f"scatter left out of the data: difference\nrms {rms('no scatter in the model'):.0f} HU (window +-200)", F["no_scatter"] - ref, (-200, 200)),
       (f"2e8 histories, unsmoothed scatter: difference\nrms {rms('low count ' + k8 + ', no smoothing'):.0f} HU (window +-200)", None, (-200, 200)), (f"2e8 histories, smoothed scatter: difference\nrms {rms('low count ' + k8):.1f} HU (window +-20)", F[k8] - ref, (-20, 20))]
if "raw_" + k8 in F: bot[2] = (bot[2][0], F["raw_" + k8] - ref, bot[2][2])
for q, (name, im, w) in zip(ax[1], bot):
    q.axis("off")
    if im is not None: q.imshow(im[c, c].T.numpy(), cmap="gray", vmin=w[0], vmax=w[1]); q.set_title(name, color="white", fontsize=8.5)
fig.text(0.005, 0.972, f"One rotation, {an['n_source']} sources, single slice at the ring plane.  Top: display window -1350 to 150 HU.  Bottom: reference and differences from it.", color="white", fontsize=9, ha="left")
fig.savefig(os.path.join(a.out, "fig_fbp.png"), dpi=170, facecolor="black"); plt.close(fig)

# ---------------------------------------------------------------- figure 3: spectrum
sp = an["spectrum"]; E = np.asarray(A["E"]); Hs = A["H"]["slot"].numpy(); fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.6)); fig.subplots_adjust(left=0.06, right=0.94, top=0.80, bottom=0.17, wspace=0.3)
q = ax[0]; nrm = lambda v: np.asarray(v) / np.asarray(v).sum(); q.plot(E, nrm(A["q_air"].numpy()), color=REF, label=f"primary in air ({sp['mean_energy_keV']['primary_air']:.1f} keV mean)"); q.plot(E, nrm(A["qp_mean"].numpy()), color=REF, ls="--", label=f"primary behind the patient ({sp['mean_energy_keV']['primary_behind_patient']:.1f})")
ns = Hs.shape[0]; q.plot(E, nrm(Hs[ns // 2 - 2: ns // 2 + 2].sum(0)), color=EST, label="scatter, centre of the arc"); q.plot(E, nrm(Hs[:3].sum(0) + Hs[-3:].sum(0)), color=RAW, label="scatter, ends of the arc"); q.set_xlim(10, 125); q.set_xlabel("photon energy (keV)"); q.set_ylabel("share of photons per keV"); q.legend(frameon=False, fontsize=7.5); q.set_title("a  Spectra", loc="left", fontweight="bold")
q = ax[1]; q.plot(np.arange(ns), sp["mean_energy_keV"]["by_slot"], "o-", color=EST, label="by position along the arc (module)"); q.set_xlabel("module along the lit arc"); q.set_ylabel("mean energy of the scatter (keV)", color=INK); q2 = q.twiny(); q2.plot(np.arange(len(sp["mean_energy_keV"]["by_row"])), sp["mean_energy_keV"]["by_row"], "s--", color=AUX, label="by detector row"); q2.set_xlabel("detector row", color=AUX); q2.grid(False)
q.axhline(sp["mean_energy_keV"]["scatter_all"], color=REF, lw=0.8, ls=":"); q.legend(frameon=False, fontsize=7.5, loc="lower center"); q2.legend(frameon=False, fontsize=7.5, loc="center"); q.set_title("b  Mean scatter energy", loc="left", fontweight="bold", y=1.17)
q = ax[2]; names = [("one_spectrum", "one spectrum\nfor the whole detector"), ("spectrum_by_slot", "one spectrum\nper arc position"), ("spectrum_by_slot_and_row", "per arc position\nand row")]; x = np.arange(3)
q.bar(x - 0.2, [100 * sp[k]["signal_rel_rms"] for k, _ in names], 0.4, color=EST, label="scatter signal error (% of mean, rms)"); q3 = q.twinx(); q3.bar(x + 0.2, [sp[k]["line_integral_rms"] for k, _ in names], 0.4, color=AUX, label="line integral error (rms)"); q3.grid(False)
q.set_xticks(x); q.set_xticklabels([n for _, n in names]); q.set_ylabel("scatter signal error (%)"); q3.set_ylabel("line integral error"); q.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 1.0)); q3.legend(frameon=False, fontsize=7.5, loc="upper right", bbox_to_anchor=(1.0, 0.9)); q.set_title("c  Error from simplifying the scatter spectrum", loc="left", fontweight="bold")
fig.savefig(os.path.join(a.out, "fig_spectrum.png"), dpi=170); plt.close(fig); print("figures written")
