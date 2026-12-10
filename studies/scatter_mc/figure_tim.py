"""Three figures answering questions about the scatter decomposition figures (CPU only).

  python figure_tim.py <scatter_demo dir with sim.pt> <aperture dir with aperture.json / aperture.pt> <out dir>

Q1  which photons are shown, and where do the scattered photons that are not shown go (fate counters + logged paths incl. off-fan modules)
Q2  why so few detected scatter paths start on the central rays (interaction map vs origin of detected scatter, fan-angle profiles, deflection angles)
Q3  1x / 2x / 4x axial detector length (beam collimated to match), same central 32 rows
"""
import os, sys, json, math, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sd, ad, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
d = torch.load(os.path.join(sd, "sim.pt"), weights_only=False, map_location="cpu"); P = {k: v.numpy() for k, v in d["paths"].items()}; S = d["S"].numpy(); hu = d["hu"].numpy(); rho = d["rho"].numpy()
v = float(d["M"][0, 0]); b = d["b"].numpy(); nx, ny, nz = hu.shape; kz = int(round(-b[2] / v)); ext = [b[0] - v / 2, b[0] + (nx - .5) * v, b[1] - v / 2, b[1] + (ny - .5) * v]
R = json.load(open(os.path.join(ad, "aperture.json"))); K = torch.load(os.path.join(ad, "aperture.pt"), weights_only=False)
CY, MA, OR, VI, YE, CH, SKY = "#52DAF2", "#FD4497", "#D16103", "#5842D2", "#FFDB6D", "#59606A", "#2F81E6"; RMOD, RSRC = 400.0, 500.0
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
nsc = P["nsc"]; lit = P["view"] >= 0; src = P["src"]; nv8 = np.minimum(nsc, 8)
first = P["vert"][:, 0]; last = P["vert"][np.arange(len(nsc)), nv8 - 1]
d0 = first - S[src]; d1 = P["hit"] - last; cosb = (d0 * d1).sum(1) / np.linalg.norm(d0, axis=1) / np.linalg.norm(d1, axis=1); back = cosb < 0   # final direction > 90 deg from emission


def fan_angle(p, s):
    """signed in-plane angle between (p - s) and the central ray (towards the ring centre), deg"""
    a = np.arctan2(p[:, 1] - s[:, 1], p[:, 0] - s[:, 0]) - np.arctan2(-s[:, 1], -s[:, 0]); return np.rad2deg((a + np.pi) % (2 * np.pi) - np.pi)


def anatomy(ax, title):
    ax.set_facecolor("black"); ax.imshow(hu[:, :, kz].T, cmap="gray", vmin=-1000, vmax=400, extent=ext, origin="lower", alpha=0.8)
    t = np.linspace(0, 2 * np.pi, 400); ax.plot(RMOD * np.cos(t), RMOD * np.sin(t), color="#9AA0A6", lw=1); ax.plot(*S[0, :2], marker="*", ms=14, color="white", zorder=5)
    ax.set_xlim(-430, 520); ax.set_ylim(-430, 430); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); [s.set_visible(False) for s in ax.spines.values()]; ax.set_title(title, loc="left", fontsize=10.5)


def paths(ax, idx, col, lw=0.45, al=0.55):
    for r in idx:
        pts = np.concatenate([S[src[r]][None], P["vert"][r, :nv8[r]], P["hit"][r][None]]); ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, alpha=al)


# ======================================================================= Q1
o = R["32"]; f = o["fate"]; sc = f["scattered at least once"]
fig = plt.figure(figsize=(17, 15)); gs = fig.add_gridspec(1, 2, wspace=0.62, left=0.2, right=0.97, top=0.9, bottom=0.62); gs2 = fig.add_gridspec(1, 2, wspace=0.06, left=0.03, right=0.97, top=0.53, bottom=0.07)
def bars(a, items, xlabel, xmax):
    y = np.arange(len(items))[::-1]; a.barh(y, [100 * x for _, x, _ in items], color=[c for _, _, c in items], height=0.62, edgecolor=CH, lw=0.6); a.set_yticks(y); a.set_yticklabels([n for n, _, _ in items]); a.set_xlim(0, xmax); a.set_xlabel(xlabel)
    for yy, (_, x, _) in zip(y, items): a.text(100 * x + xmax / 80, yy, f"{100 * x:.2g}%" if x < 0.1 else f"{100 * x:.0f}%", va="center")
a = fig.add_subplot(gs[0, 0]); items = [("unscattered, reaches the detector ring", f["unscattered, detected"], SKY), ("unscattered, lost in gaps between modules", f["unscattered, missed"], SKY), ("absorbed without scattering", f["absorbed, never scattered"], VI),
    ("scattered at least once", sc, OR)]
bars(a, items, "% of all emitted photons", 55); a.set_title("A  Every emitted photon (32 mm detector)", loc="left")
a = fig.add_subplot(gs[0, 1]); fw, bw = f["scattered, missed, forward"], f["scattered, missed, backward"]
parts = [("absorbed in the patient", f["absorbed after scatter"], OR), ("leaves, misses the ring (forward)", fw, MA), ("leaves, misses the ring (backward)", bw, "#FCA9C9"), ("hits modules outside the fan", o["unlit_fraction_of_emitted"], YE), ("hits the lit modules (shown)", o["lit_fraction_of_emitted"], CY)]
bars(a, [(n, x / sc, c) for n, x, c in parts], "% of scattered photons", 60)
a.set_title(f"B  The {100 * sc:.0f}% that scatter: {100 * o['lit_fraction_of_emitted'] / sc:.1f}% reach the lit modules,\n{100 * (o['lit_fraction_of_emitted'] + o['unlit_fraction_of_emitted']) / sc:.1f}% reach any module", loc="left")
sel = np.random.default_rng(1); s0 = src == 0
def seg(ax, idx, col, n=350):
    idx = sel.permutation(idx)[:n]
    for r in idx:
        pts = np.concatenate([first[r][None], P["vert"][r, 1:nv8[r]], P["hit"][r][None]]); ax.plot(pts[:, 0], pts[:, 1], color=col, lw=0.45, alpha=0.6)
    ax.scatter(first[idx, 0], first[idx, 1], s=4, color="white", zorder=4)
n_l, n_f, n_b = int((s0 & lit).sum()), int((s0 & ~lit & ~back).sum()), int((s0 & ~lit & back).sum())
a = fig.add_subplot(gs2[0, 0]); anatomy(a, f"C  Shown in the decomposition figures: scatter on the lit modules\n({n_l} logged photons of source 0; 350 drawn from the first scatter point on)"); seg(a, np.nonzero(s0 & lit)[0], CY)
a = fig.add_subplot(gs2[0, 1]); anatomy(a, f"D  Not shown: scatter on the other modules\n(backscatter {n_b}, forward {n_f} logged photons of source 0; 350 drawn)"); seg(a, np.nonzero(s0 & ~lit & back)[0], MA, 260); seg(a, np.nonzero(s0 & ~lit & ~back)[0], YE, 90)
a.legend(handles=[Line2D([], [], color=MA, lw=2, label="backscatter (turned > 90 deg)"), Line2D([], [], color=YE, lw=2, label="forward, outside the fan")], loc="lower left", frameon=False, labelcolor="white", fontsize=9)
fig.text(0.5, 0.02, "White dots = first scatter point; star = source 0; grey circle = detector ring (sources sit outside it). Photons absorbed in the patient or leaving through the ring gaps are counted (A, B) but their paths are not logged.\n"
         "On the ring, backscatter on unlit modules outnumbers the scatter on the lit modules about 3 to 1 for this source; it matters only if those modules are read out while this source fires.", ha="center", fontsize=9, color=CH)
fig.suptitle("Q1  The decomposition figures show only scattered photons that reach the lit modules; backscatter is simulated but lands on other modules or misses the ring\n"
             "chest patient valid_108_a_1, 120 kVp, 50 sources, 32 mm detector, no anti-scatter grid; 2e9 histories with end-of-history counters", fontsize=11.5)
fig.savefig(os.path.join(out, "fig_q1_photon_fate.png"), dpi=140); plt.close(fig); print("q1")

# ======================================================================= Q2
fig = plt.figure(figsize=(17, 11)); gs = fig.add_gridspec(2, 3, hspace=0.34, wspace=0.3, left=0.05, right=0.955, top=0.9, bottom=0.07)
# A: where photons of source 0 interact (60 keV, central slice, in-plane fan) vs B: where the detected scatter came from
mu = rho[:, :, kz] * 0.0206; xs_ = b[0] + np.arange(nx) * v; ys_ = b[1] + np.arange(ny) * v; X, Y = np.meshgrid(xs_, ys_, indexing="ij"); s = S[0]; n_st = 400
tt = np.linspace(0, 1, n_st)[:, None, None]; PX = s[0] + tt * (X - s[0]); PY = s[1] + tt * (Y - s[1]); ix = np.clip(np.round((PX - b[0]) / v).astype(int), 0, nx - 1); iy = np.clip(np.round((PY - b[1]) / v).astype(int), 0, ny - 1)
inside = (PX >= ext[0]) & (PX <= ext[1]) & (PY >= ext[2]) & (PY <= ext[3]); Lint = (mu[ix, iy] * inside).sum(0) * np.hypot(X - s[0], Y - s[1]) / n_st; r = np.hypot(X - s[0], Y - s[1])
inter = mu * np.exp(-Lint) / r; fanpix = np.abs(fan_angle(np.stack([X.ravel(), Y.ravel()], 1), np.repeat(s[None], X.size, 0))).reshape(X.shape) < 33; inter[~fanpix | (rho[:, :, kz] < 0.2)] = 0
a = fig.add_subplot(gs[0, 0]); anatomy(a, "A  Where photons from source 0 first interact\n(log scale, 2 decades; 60 keV, central slice)"); im = np.ma.masked_less(inter / np.quantile(inter[inter > 0], 0.995), 0.01).clip(max=1)
a.imshow(np.log10(im.T), cmap="magma", extent=ext, origin="lower", alpha=0.9, vmin=-2, vmax=0)
a = fig.add_subplot(gs[0, 1]); anatomy(a, "B  Where the detected single scatter came from\n(scatter points of source 0 that reach the lit modules)"); m1 = s0 & lit & (nsc == 1)
for r_ in np.nonzero(m1)[0][:250]: a.plot([S[0, 0], first[r_, 0], P["hit"][r_, 0]], [S[0, 1], first[r_, 1], P["hit"][r_, 1]], color=CY, lw=0.35, alpha=0.4)
a.scatter(first[m1, 0], first[m1, 1], s=5, color=YE, zorder=4, label=f"scatter point ({int(m1.sum())})"); a.legend(loc="lower left", frameon=False, labelcolor="white", fontsize=9)
# C: per fan angle
a = fig.add_subplot(gs[0, 2]); x = np.array(R["32"]["fan_deg"]); T = np.array(R["32"]["fan_T"]); sd_ = np.array(R["32"]["fan_detected_scatter"]); m = np.abs(x) < 33; pint = 1 - T
a.plot(x[m], 100 * pint[m], color=CH, lw=2, label="interacts in the patient (%)"); a.set_ylim(0, 110); a.set_ylabel("% of photons that interact"); a.set_xlabel("emission angle in the fan (deg, 0 = central ray)")
bb = a.twinx(); bb.spines["right"].set_visible(True); ratio = np.where(pint > 0.3, sd_ / np.maximum(pint, 1e-9), np.nan)
bb.plot(x[m], 1e4 * sd_[m], color=MA, lw=2, ls="--", label="detected scatter per 10,000 emitted"); bb.plot(x[m], 1e4 * ratio[m], color=SKY, lw=2, ls=":", label="detected scatter per 10,000 that interact"); bb.set_ylabel("per 10,000 photons, per degree"); bb.set_ylim(0, 4.2)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = bb.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.8, handlelength=1.6, loc="center", bbox_to_anchor=(0.5, 0.64))
c0 = np.abs(x) < 2; ed = (np.abs(x) > 10) & (pint > 0.3) & (pint < 0.9); a.set_title(f"C  Central rays interact most, but each interaction is\n{np.nanmean(ratio[ed]) / np.nanmean(ratio[c0]):.1f}x less likely to be detected than at the body edge", loc="left", fontsize=10.5)
# D: emission angle vs detection angle (all sources, lit, single scatter)
a = fig.add_subplot(gs[1, 0]); ms = lit & (nsc == 1); ea = fan_angle(first[ms], S[src[ms]]); da = fan_angle(P["hit"][ms], S[src[ms]])
H, xe, ye = np.histogram2d(ea, da, bins=60, range=[[-30, 30], [-30, 30]]); a.imshow(np.log10(H.T + 1), origin="lower", extent=[-30, 30, -30, 30], cmap="magma", aspect="equal"); a.plot([-30, 30], [-30, 30], color="white", lw=0.8, ls="--")
a.set_xlabel("emission angle (deg)"); a.set_ylabel("angle of the detector pixel it lands on (deg)"); a.set_title(f"D  Detected scatter lands near its own ray\n(single scatter, all sources; median shift {np.median(np.abs(da - ea)):.1f} deg)", loc="left", fontsize=10.5)
# E: deflection angle histograms
a = fig.add_subplot(gs[1, 1]); th = np.rad2deg(np.arccos(np.clip(cosb[ms], -1, 1))); ray = (P["ray"][ms] & 1) > 0; bins = np.arange(0, 181, 3)
a.hist(th[ray], bins, color=YE, edgecolor=CH, lw=0.4, alpha=0.9, label=f"Rayleigh (median {np.median(th[ray]):.0f} deg)"); a.hist(th[~ray], bins, color=VI, alpha=0.65, label=f"Compton (median {np.median(th[~ray]):.0f} deg)")
a.set_xlabel("deflection angle of detected single scatter (deg)"); a.set_ylabel("photons (logged)"); a.legend(frameon=False); a.set_title("E  Detected scatter is forward-peaked:\nonly small deflections still hit the far arc", loc="left", fontsize=10.5)
# F: scatter-to-primary vs fan angle, one source
a = fig.add_subplot(gs[1, 2]); t = K[32]["tot"]; p = K[32]["T"]; sm = t.mean(1).numpy(); pm = p.mean(1).numpy(); u = np.arange(len(sm)) / 32
a.semilogy(u, pm, color=CH, lw=2, label="primary"); a.semilogy(u, sm, color=MA, lw=2, ls="--", label="scatter (all orders)"); a.set_ylabel("fraction of air signal"); a.set_xlabel("detector module along the lit arc (source 0)")
bb = a.twinx(); bb.spines["right"].set_visible(True); bb.plot(u, sm / pm, color=SKY, lw=1.6, ls=":", label="scatter / primary"); bb.set_ylabel("scatter / primary"); bb.set_ylim(0, 1)
h1, l1 = a.get_legend_handles_labels(); h2, l2 = bb.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, frameon=False, fontsize=8.5, loc="upper center")
a.set_title("F  In absolute terms scatter is flat across the arc;\nrelative to primary it is highest behind the body", loc="left", fontsize=10.5)
fig.suptitle("Q2  Why few detected scatter paths start on the central rays: they interact the most, but their scatter must cross the rest of the body and is mostly absorbed;\n"
             "the scatter that survives is forward-directed and lands close to its own ray.   Same patient and geometry as the decomposition figures (32 mm detector, 120 kVp).", fontsize=11.5)
fig.savefig(os.path.join(out, "fig_q2_central_rays.png"), dpi=140); plt.close(fig); print("q2")

# ======================================================================= Q3
rows = [32, 64, 128]; COL = {32: CH, 64: SKY, 128: MA}; LS = {32: "-", 64: "--", 128: "-."}; MK = {32: "o", 64: "s", 128: "^"}; NM = {32: "32 mm (1x)", 64: "64 mm (2x)", 128: "128 mm (4x)"}
fig, ax = plt.subplots(2, 2, figsize=(16, 10)); fig.subplots_adjust(hspace=0.38, wspace=0.24, top=0.88, bottom=0.07, left=0.06, right=0.955)
a = ax[0, 0]; bot = np.zeros(3); OC = [CY, MA, OR, VI]; OL = ["1st order", "2nd order", "3rd order", "4th order and higher"]
for n, cc, l in zip(["1", "2", "3", "4+"], OC, OL):
    vv = np.array([100 * R[str(q)]["central32"]["by_order"][n] for q in rows]); a.bar(range(3), vv, 0.6, bottom=bot, color=cc, label=l, edgecolor=CH, lw=0.5); bot += vv
for i, q in enumerate(rows): a.text(i, bot[i] + 0.02, f"{bot[i]:.2f}% ({bot[i] / bot[0]:.1f}x)", ha="center")
a.set_xticks(range(3)); a.set_xticklabels([NM[q] for q in rows]); a.set_ylabel("scatter per pixel behind the body (% of air)"); a.set_ylim(0, 1.35); a.legend(frameon=False, loc="upper left"); a.set_title("A  Scatter on the same central 32 rows, by order", loc="left")
a = ax[0, 1]
for q in rows:
    t = K[q]["tot"]; p = K[q]["T"]; cs = slice(q // 2 - 16, q // 2 + 16); s_ = (t[:, cs].mean(1) / p[:, cs].mean(1)).numpy(); a.plot(np.arange(len(s_)) / 32, s_, color=COL[q], ls=LS[q], lw=1.6, label=f"{NM[q]}: median behind body {R[str(q)]['central32']['spr_body_median']:.2f}")
a.set_xlabel("detector module along the lit arc (source 0)"); a.set_ylabel("scatter / primary (central 32 rows)"); a.set_ylim(0, a.get_ylim()[1] * 1.3); a.legend(frameon=False, loc="upper center"); a.set_title("B  Scatter-to-primary ratio across the fan", loc="left")
a = ax[1, 0]
for q in rows: sr = K[q]["spr_row"].numpy(); zz = np.arange(q) - (q - 1) / 2; a.plot(zz, sr, color=COL[q], ls=LS[q], marker=MK[q], ms=3, markevery=max(1, q // 16), lw=1.6, label=NM[q])
a.axvspan(-16, 16, color="#E5EAF0", zorder=0); a.text(0, 0.03, "central 32 rows", ha="center", fontsize=9, color=CH); a.set_xlabel("detector row from the centre (mm)"); a.set_ylabel("median scatter / primary behind the body"); a.legend(frameon=False, loc="upper right"); a.set_ylim(0, None)
a.set_title("C  Scatter-to-primary along the axial direction", loc="left")
a = ax[1, 1]; L = np.array(rows, float); sp = np.array([R[str(q)]["central32"]["spr_body_median"] for q in rows]); smn = np.array([R[str(q)]["central32"]["scatter_mean_body"] for q in rows]); sh1 = np.array([R[str(q)]["share"]["1"] for q in rows])
a.plot(L, smn / smn[0], color=MA, marker="o", lw=2, label="scatter behind the body (central rows)"); a.plot(L, sp / sp[0], color=SKY, marker="s", ls="--", lw=2, label="median scatter / primary (central rows)"); a.plot(L, L / 32, color="#9AA0A6", lw=1, ls=":", label="proportional to length")
a.set_xscale("log", base=2); a.set_xticks(L); a.set_xticklabels([NM[q] for q in rows]); a.set_ylabel("relative to 32 mm"); a.set_xlabel("axial detector length (beam collimated to match)"); a.legend(frameon=False, loc="upper left")
a.text(0.98, 0.04, "1st-order share of the scatter\n" + "\n".join(f"{NM[q]}: {100 * s1:.0f}%" for q, s1 in zip(rows, sh1)), transform=a.transAxes, ha="right", va="bottom", fontsize=9, color=CH)
a.set_title("D  Growth with length (nearly proportional)", loc="left")
fig.suptitle("Q3  Scatter vs axial detector length 1x / 2x / 4x (beam widened with the detector, same photons per ray, no anti-scatter grid)\nchest patient valid_108_a_1, 50 sources, 120 kVp; 2, 4 and 8 x 10^9 histories", fontsize=12)
fig.savefig(os.path.join(out, "fig_q3_axial_length.png"), dpi=140); plt.close(fig)
tab = [dict(length=NM[q], scatter_pct_air=100 * R[str(q)]["central32"]["scatter_mean_body"], spr_median=R[str(q)]["central32"]["spr_body_median"], spr_mean=R[str(q)]["central32"]["spr_body_mean"], first_order=R[str(q)]["share"]["1"], spr_all_rows=R[str(q)]["spr_body_median"], lit_pct_emitted=100 * R[str(q)]["lit_fraction_of_emitted"]) for q in rows]
json.dump(dict(q3=tab), open(os.path.join(out, "tim_tables.json"), "w"), indent=1); print("q3", json.dumps(tab, indent=1))
