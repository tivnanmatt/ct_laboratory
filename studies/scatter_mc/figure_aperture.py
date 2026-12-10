"""python figure_aperture.py <dir with aperture.json / aperture.pt>"""
import sys, json, os, numpy as np, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = sys.argv[1]; r = json.load(open(os.path.join(d, "aperture.json"))); k = torch.load(os.path.join(d, "aperture.pt"), weights_only=False); rows = [32, 64, 128]; COL = {32: "#3A3A3A", 64: "#1F77B4", 128: "#E0218A"}; LS = {32: "-", 64: "--", 128: "-."}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); fig, ax = plt.subplots(2, 2, figsize=(16, 9.2)); fig.subplots_adjust(hspace=0.42, wspace=0.22, top=0.88, bottom=0.08, left=0.26, right=0.94)
# A: fate at 1x
f = r["32"]["fate"]; o = r["32"]; items = [("unscattered, reaches the detector ring", f["unscattered, detected"]), ("unscattered, lost in gaps between modules", f["unscattered, missed"]), ("absorbed without scattering", f["absorbed, never scattered"]), ("scattered, then absorbed in the patient", f["absorbed after scatter"]), ("scattered, leaves the patient, misses the ring", f["scattered, missed, forward"] + f["scattered, missed, backward"]), ("scattered, hits modules outside the fan", o["unlit_fraction_of_emitted"]), ("scattered, hits the lit modules", o["lit_fraction_of_emitted"])]
c = ["#8A8D8F"] * 3 + ["#1F77B4"] * 4; y = np.arange(len(items))[::-1]; a = ax[0, 0]; a.barh(y, [100 * v for _, v in items], color=c, height=0.62); a.set_yticks(y); a.set_yticklabels([n for n, _ in items]); a.set_xlim(0, 45); a.set_xlabel("% of emitted photons")
for yy, (_, v) in zip(y, items): a.text(100 * v + 0.6, yy, f"{100 * v:.2g}%" if v < 0.1 else f"{100 * v:.0f}%", va="center")
a.set_title("A  Where the photons go (32 mm detector)", loc="left")
# B: fan angle
a = ax[0, 1]; x = np.array(o["fan_deg"]); T = np.array(o["fan_T"]); s = np.array(o["fan_detected_scatter"]); m = np.abs(x) < 33; a.plot(x[m], 100 * (1 - T[m]), color="#3A3A3A", lw=2, label="interacts in the patient (left axis)"); a.set_ylabel("% of photons that interact"); a.set_ylim(0, 125); a.set_yticks(range(0, 101, 25)); a.set_xlabel("angle at which the photon leaves the source (deg, 0 = centre)")
b = a.twinx(); b.spines["right"].set_visible(True); b.plot(x[m], 1e4 * s[m], color="#1F77B4", lw=2, ls="--", label="scattered and detected on the lit modules (right axis)"); b.set_ylabel("per 10,000 emitted photons, per degree", color="#1F77B4"); b.set_ylim(0, 1.25); h = a.get_legend_handles_labels(); g = b.get_legend_handles_labels(); a.legend(h[0] + g[0], h[1] + g[1], frameon=False, fontsize=9, loc="upper center"); a.set_title("B  Central photons: most interactions, less detected scatter", loc="left")
# C: SPR by order
a = ax[1, 0]; w = 0.6; bot = np.zeros(3); C = ["#1F77B4", "#E0218A", "#E08A00", "#5B3FA0"]; L = ["1st order", "2nd order", "3rd order", "4th order and higher"]
for n, cc, l in zip(["1", "2", "3", "4+"], C, L): v = np.array([100 * r[str(q)]["central32"]["by_order"][n] for q in rows]); a.bar(range(3), v, w, bottom=bot, color=cc, label=l, edgecolor="white"); bot += v
for i, q in enumerate(rows): a.text(i, bot[i] + 0.02, f"{bot[i]:.2f}%", ha="center")
a.set_xticks(range(3)); a.set_xticklabels(["32 mm (1x)", "64 mm (2x)", "128 mm (4x)"]); a.set_ylabel("scatter per pixel behind the body (% of air)"); a.set_ylim(0, 1.3); a.legend(frameon=False, loc="upper left"); a.set_xlabel("axial detector length (beam collimated to match)"); a.set_title("C  Scatter on the same central 32 rows", loc="left")
# D: SPR profile one source
a = ax[1, 1]
for q in rows: t = k[q]["tot"]; p = k[q]["T"]; cs = slice(q // 2 - 16, q // 2 + 16); s_ = (t[:, cs].mean(1) / p[:, cs].mean(1)).numpy(); a.plot(np.arange(len(s_)) / 32, s_, color=COL[q], ls=LS[q], lw=1.5, label=f"{q} mm: median behind the body {r[str(q)]['central32']['spr_body_median']:.2f} (all sources)")
a.set_xlabel("detector module along the lit arc (one source)"); a.set_ylabel("scatter / primary"); a.set_ylim(0, a.get_ylim()[1] * 1.3); a.legend(frameon=False, loc="upper center"); a.set_title("D  Scatter-to-primary ratio, central 32 rows", loc="left")
fig.suptitle("Monte Carlo scatter vs axial detector length: chest patient valid_108_a_1, 50 sources, 120 kVp, no anti-scatter grid", fontsize=12); fig.savefig(os.path.join(d, "fig_aperture.png"), dpi=140); print("ok")
