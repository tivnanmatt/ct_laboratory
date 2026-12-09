"""One-case 20-source comparison from the RunPod pipeline outputs (ct_laboratory pipeline, cfg_one_case_a/b):
reads <out>/<case>/metrics.json + DICOM of each arm, writes compare_table.csv, eval_pod.json and recon_compare_pod.png.
usage: pod_compare.py [outputs_root]   (default /data/ctrate_pipeline/generative)"""
import sys, os, glob, json, numpy as np
A_ = "/data/home_offload_20261004/recon-dev_workspace/20261201_ctrate_staticct_sweep"; sys.path.insert(0, f"{A_}/code")
import vct_style as vs, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; import pydicom; vs.rc()
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/data/ctrate_pipeline/generative"; CASE = "valid_108_a_1"; OUT = f"{ROOT}/figs"; os.makedirs(OUT, exist_ok=True)
ma = json.load(open(f"{ROOT}/outputs/{CASE}/metrics.json")); mb = json.load(open(f"{ROOT}/outputs_dps/{CASE}/metrics.json"))
arms = {**ma["arms"], **{k: v for k, v in mb["arms"].items() if k != "reference"}}
NM = [("reference", "Original rotating CT", f"{ROOT}/outputs/{CASE}/reference"), ("fbp_mAs16", "FBP", None), ("eigen_fbp_mAs16", "Eigen FBP", None),
      ("iterative_mAs16", "Iterative (PLS)", None), ("dps_mAs16", "DPS, MAISI prior", f"{ROOT}/outputs_dps/{CASE}/dps_mAs16"), ("flower_mAs16", "Flower, MAISI prior", None)]
NM = [(k, n, d or f"{ROOT}/outputs/{CASE}/{k}") for k, n, d in NM if k in arms]
def load(d):
    f = sorted(glob.glob(f"{d}/dicom/*.dcm")); return np.stack([pydicom.dcmread(x).pixel_array.T.astype(np.float32) for x in f], 2)
V = {k: load(d) for k, _, d in NM}; ref = V["reference"]; body = ref > -200
thr = json.load(open(f"{A_}/data/cohort_thresholds.json")); lab = ma["labels"]; P0 = arms["reference"]["probability"]; F_ = list(P0)
T = np.array([float(thr[f]) if not isinstance(thr[f], dict) else float(thr[f]["threshold"]) for f in F_]); p0 = np.array([P0[f] for f in F_]); L = np.array([lab[f] for f in F_]).astype(bool)
rows = []
for k, n, _ in NM:
    r = dict(arm=k, name=n)
    if k != "reference":
        a = arms[k]; p = np.array([a["probability"][f] for f in F_])
        r.update(rmse_lung_hu=a["rmse_hu"], psnr_db=a["psnr_db"], ssim=a["ssim"], lpips=a["lpips"], rmse_body_hu=float(np.sqrt(((V[k] - ref)[body] ** 2).mean())),
                 mean_abs_dP=float(np.abs(p - p0).mean()), decisions_equal_original=int(((p >= T) == (p0 >= T)).sum()), correct_vs_radiologist=int(((p >= T) == L).sum()), recon_s=a["reconstruction_s"])
    else: r.update(correct_vs_radiologist=int(((p0 >= T) == L).sum()))
    rows.append(r)
import csv
with open(f"{OUT}/compare_table.csv", "w") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[1].keys())); w.writeheader(); [w.writerow({k: r.get(k, "") for k in rows[1]}) for r in rows]
json.dump(dict(rows=rows, labels=lab, thresholds=dict(zip(F_, T.tolist()))), open(f"{OUT}/eval_pod.json", "w"), indent=1)
for r in rows: print({a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
nz = ref.shape[2]; ka = int(nz * 0.70); kc = 256 + 25; n = len(NM); W = 7.4; w = W / n; hc = nz * 1.5 / 384.0; TOP = 0.62; Hh = w * (2 + hc + 1) + TOP
fig, ax = plt.subplots(4, n, figsize=(W, Hh), gridspec_kw=dict(height_ratios=[1, 1, 1, hc], hspace=0.04, wspace=0.04, left=0.035, right=0.999, top=1 - TOP / Hh, bottom=0.002))
for j, ((k, nme, _), r) in enumerate(zip(NM, rows)):
    v = V[k]; a = v[:, :, ka].T; zo = a[150:330, 120:300]
    for i, (im, lo, hi, asp) in enumerate([(a, -1350, 150, 1), (zo, -1350, 150, 1), (a, -160, 240, 1), (v[:, kc, :].T[::-1], -1350, 150, 2.0)]): ax[i, j].imshow(im, cmap="gray", vmin=lo, vmax=hi, aspect=asp); vs.borderless(ax[i, j])
    c = vs.ORIG if k == "reference" else vs.SRC[20]
    ax[0, j].text(0.5, 1 + 0.44 / w, nme, transform=ax[0, j].transAxes, ha="center", va="center", fontsize=6.6, fontweight="bold", color=vs.text_on(c), bbox=dict(boxstyle="square,pad=0.25", fc=c, ec=vs.EDGE if c in vs.LIGHT else "none", lw=0.3))
    t = f"CT-CLIP {r['correct_vs_radiologist']}/18 correct\n " if k == "reference" else f"RMSE {r['rmse_lung_hu']:.0f} HU, SSIM {r['ssim']:.2f}\nmean |ΔP| {r['mean_abs_dP']:.3f}, {r['correct_vs_radiologist']}/18"
    ax[0, j].text(0.5, 1 + 0.16 / w, t, transform=ax[0, j].transAxes, ha="center", va="center", fontsize=5.6, color=vs.INK, linespacing=1.2)
for i, l in enumerate(("Axial, lung", "Zoom, lung", "Axial, soft tissue", "Coronal, lung")): ax[i, 0].set_ylabel(l, fontsize=7)
fig.savefig(f"{OUT}/recon_compare_pod.png", dpi=300); print("fig", f"{OUT}/recon_compare_pod.png")
