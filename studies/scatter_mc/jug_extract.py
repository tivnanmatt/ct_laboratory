"""Water jug 10-29: measured post-log line integrals + calibrated helical geometry for a few rotations, and the pipeline reconstruction.
CPU only.   python jug_extract.py <out_dir> [rot ...]"""
import sys, os, json, numpy as np, torch
P = "/data/2026-10-29 - Water Jug Package/2026-10-29 15-36-54.684 - Water Jug Scan/processing/"
out = sys.argv[1]; rots = [int(r) for r in sys.argv[2:]] or [45, 46, 47, 48]
g = torch.load(P + "calibrations/geometry-3b2f46f6f4f8/geometry.pt", weights_only=False, map_location="cpu")
s = torch.load(P + "corrections/sinogram-18b790a8fb7b/sinogram.pt", weights_only=False, map_location="cpu", mmap=True)
print({k: g[k] for k in ("pitch_u", "pitch_v", "n_u", "n_v", "n_rot", "dz_rot", "z_mid")}, s["units"], s["order"])
meta = g["meta"]; rec = json.load(open(P + "reconstructions/helix_recon-86b721336341/helix_recon.json"))
vol = np.load(P + "reconstructions/helix_recon-86b721336341/volume_fov600_256.npy", mmap_mode="r")
print("volume", vol.shape, vol.dtype, float(np.nanmin(vol[::4, ::4, ::4])), float(np.nanmax(vol[::4, ::4, ::4])))
res = json.loads(rec["results"].replace("'", '"').replace("None", "null").replace("True", "true").replace("False", "false")) if isinstance(rec["results"], str) else rec["results"]
lv = [l for l in res["600"]["levels"] if l["name"] == "fov600_256"][0]; print("level", {k: lv[k] for k in lv if k != "levels"})
torch.save(dict(S=g["S"], C=g["C"], U=g["U"], V=g["V"], pitch_u=g["pitch_u"], pitch_v=g["pitch_v"], n_u=g["n_u"], n_v=g["n_v"], dz_rot=g["dz_rot"], z_mid=g["z_mid"],
                view_source=torch.tensor(meta["view_source_id"]), view_module=torch.tensor(meta["view_module"]), helix=meta["helix"], stage_axis=meta["stage_axis"], rots=rots,
                l=torch.stack([s["y"][r].clone() for r in rots]), w=torch.stack([s["w"][r].clone() for r in rots]), vol=torch.from_numpy(np.array(vol)), level=lv, rec_meta={k: rec[k] for k in rec if k != "results"}),
           os.path.join(out, "jug_data.pt"))
print("saved", os.path.join(out, "jug_data.pt"))
