"""Figure of recon.py:   python figure_recon.py --out OUT"""
import argparse, json, os, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("--out", default="recon"); a = p.parse_args(); F = torch.load(os.path.join(a.out, "recon.pt"), weights_only=False); J = json.load(open(os.path.join(a.out, "recon.json"))); M = J["metrics"]; t = F["truth"]; c = slice(8, 132)
cols = [("fbp", "ramp FBP of -log(data)", 200), ("poly", "model-based, polyenergetic,\nno scatter term", 200), ("poly_mc", "model-based, low-count Monte Carlo\nscatter inside the model", 50), ("poly_true", "model-based, true scatter given\n(best case)", 50)]
fig, ax = plt.subplots(2, 5, figsize=(16.5, 7.4), facecolor="black"); fig.subplots_adjust(left=0.005, right=0.995, top=0.88, bottom=0.01, wspace=0.02, hspace=0.16)
ax[0, 0].imshow(t[c, c].T, cmap="gray", vmin=-1350, vmax=150); ax[0, 0].set_title("object (3 mm tissue model)", color="white", fontsize=9); ax[1, 0].axis("off"); ax[0, 0].axis("off")
ax[1, 0].text(0.02, 0.95, "Data: polyenergetic primary +\nhigh-count Monte Carlo scatter,\none rotation, %d sources, no noise.\n\nSoft-tissue error is measured\n6 mm or more inside soft tissue.\n\nSeconds on one RTX 4090:\nFBP %.1f\nmodel-based, no scatter %.0f\nscatter inside the model %.0f" % (200, J["seconds"]["fbp_s"], J["seconds"]["poly_s"], J["seconds"]["poly_mc_s"]), color="white", fontsize=9, va="top", transform=ax[1, 0].transAxes)
for q, (k, name, w) in zip(ax.T[1:], cols):
    q[0].imshow(F[k][c, c].T, cmap="gray", vmin=-1350, vmax=150); q[0].set_title(name, color="white", fontsize=9); q[0].axis("off")
    q[1].imshow((F[k] - t)[c, c].T, cmap="gray", vmin=-w, vmax=w); q[1].axis("off"); q[1].set_title("difference from object (window +-%d HU)\nsoft tissue: mean %+.0f HU, rms %.0f HU" % (w, M[k]["mean_soft"], M[k]["rms_soft"]), color="white", fontsize=9)
fig.text(0.005, 0.955, "Reconstruction of one rotation with scatter in the data.  Top: display window -1350 to 150 HU.", color="white", fontsize=10, ha="left")
fig.savefig(os.path.join(a.out, "fig_recon.png"), dpi=150, facecolor="black"); print("figure written")
