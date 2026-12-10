"""Runs MC-GPU (fixed-ring build + history log, see mcgpu_patch.py) on a voxel tissue model for a ring given as a VoxelProjector3D view table.

Frames: ct_laboratory world (mm, voxel centre = M (i, j, k) + b, M diagonal) <-> MC-GPU (cm, voxel box corner at the origin).
One run fires every listed source with equal probability; the history log labels each detected scattered photon with its source, so one run
gives the scatter field of every source.  The MC image tally (all sources summed) is kept for checks of the primary.
"""
import gzip, os, struct, subprocess, time
from pathlib import Path
import numpy as np, torch
from .mcgpu_patch import HREC_MAXV, HREC_W, MAGIC
from .tissue import TISSUES

MAX_SOURCES = 256                                    # MAX_NUM_SOURCES of the build


def ring_panels(views, pairs):
    """view table [n_view, 19] (S, C, U, V, N, pu, pv, nu, nv) + pairs [n_view, 2] -> dict of unique sources / panels (numpy, mm)"""
    v = views.detach().cpu().double().numpy(); p = pairs.cpu().numpy(); ns, npan = int(p[:, 0].max()) + 1, int(p[:, 1].max()) + 1
    S = np.zeros((ns, 3)); C = np.zeros((npan, 3)); U = np.zeros((npan, 3)); V = np.zeros((npan, 3)); N = np.zeros((npan, 3))
    S[p[:, 0]] = v[:, 0:3]; C[p[:, 1]] = v[:, 3:6]; U[p[:, 1]] = v[:, 6:9]; V[p[:, 1]] = v[:, 9:12]; N[p[:, 1]] = v[:, 12:15]
    pu, pv, nu, nv = v[0, 15], v[0, 16], int(v[0, 17]), int(v[0, 18])
    assert np.allclose(v[:, 15:19], v[0, 15:19]), "MC-GPU needs the same pixel grid on every panel"
    seen = np.zeros(npan, bool); seen[p[:, 1]] = True; assert seen.all(), "every panel must be lit by at least one source"
    view_of = -np.ones((ns, npan), np.int64); view_of[p[:, 0], p[:, 1]] = np.arange(len(p))
    return dict(S=S, C=C, U=U, V=V, N=N, pu=pu, pv=pv, nu=nu, nv=nv, pairs=p, view_of=view_of)


class MCGPU:
    def __init__(self, home=None, work="/tmp/mcgpu", gpu=0):
        """home: folder with MC-GPU_v1.3.x and MC-GPU_material_files/ (default $MCGPU_HOME)"""
        self.home = Path(home or os.environ.get("MCGPU_HOME", "/opt/mcgpu")); self.work = Path(work); self.gpu = gpu
        self._omega = {}; self.exe = self.home / "MC-GPU_v1.3.x"; assert self.exe.exists(), f"no MC-GPU build at {self.exe} (see mcgpu_patch.py)"

    # ---------------------------------------------------------------- inputs
    @staticmethod
    def write_phantom(path, k, rho, d_mm):
        """k [X, Y, Z] class index (order of TISSUES), rho [X, Y, Z] g/cm^3 -> penEasy voxel file (x fastest)"""
        kk = (k.detach().cpu().numpy().astype(np.int64) + 1).transpose(2, 1, 0).ravel(); rr = rho.detach().cpu().numpy().transpose(2, 1, 0).ravel()
        nx, ny, nz = k.shape
        hd = ("[SECTION VOXELS HEADER v.2008-04-13]\n" f"  {nx}  {ny}  {nz}     No. OF VOXELS IN X,Y,Z\n" f" {d_mm[0]/10:.5f} {d_mm[1]/10:.5f} {d_mm[2]/10:.5f}     VOXEL SIZE (cm) ALONG X,Y,Z\n"
              " 1                  COLUMN NUMBER WHERE MATERIAL ID IS LOCATED\n 2                  COLUMN NUMBER WHERE THE MASS DENSITY IS LOCATED\n 0                  BLANK LINES AT END OF X,Y-CYCLES (1=YES,0=NO)\n[END OF VXH SECTION]\n")
        body = "\n".join(np.char.add(np.char.add(kk.astype(str), " "), np.char.mod("%.4f", rr)).tolist()) + "\n"
        with gzip.open(path, "wt", compresslevel=1) as f: f.write(hd); f.write(body)

    @staticmethod
    def write_spectrum(path, e_keV, w):
        """bin centres e_keV (uniform), photon weights w -> MC-GPU spectrum file; bins outside the 5-120 keV material tables must be empty"""
        e = np.asarray(e_keV, float); w = np.asarray(w, float); de = e[1] - e[0]; lo = e - de / 2; ok = (lo >= 5.0) & (lo + de <= 120.0 + 1e-6)
        assert w[~ok].sum() <= 1e-6 * w.sum(), "spectrum has photons outside 5-120 keV (MC-GPU material tables)"
        lo, w = lo[ok], w[ok]; keep = np.nonzero(w > 0)[0]; lo, w = lo[keep[0]:keep[-1] + 1], w[keep[0]:keep[-1] + 1]
        with open(path, "w") as f:
            f.write("# ct_laboratory spectrum\n#  Energy [eV]    photons\n")
            for a, b in zip(lo, w): f.write(f" {a*1e3:.1f}  {max(b, 0.0) / w.max():.6e}\n")
            f.write(f" {(lo[-1] + de)*1e3:.1f}  -1.0\n")

    def geometry(self, G, sources, corner_mm, z_half_mm=None):
        """source frames, shared aperture and far-wall z collimator.  z_half_mm: half width of the beam along z AT THE DETECTOR (default: the
        detector rows exactly)."""
        S, C, U, V, N = G["S"], G["C"], G["U"], G["V"], G["N"]; nu, nv, pu, pv = G["nu"], G["nv"], G["pu"], G["pv"]
        axis = C[:, :2].mean(0); Rd = np.linalg.norm(C[:, :2] - axis, axis=1); assert Rd.std() < 0.01 * Rd.mean() and np.abs(N[:, 2]).max() < 0.02, "MC-GPU wrapper: panels must form a ring around z (radial spread < 1 %, panel tilt < ~1 deg)"
        zc = float(C[:, 2].mean()); zh = float(nv * pv / 2 if z_half_mm is None else (z_half_mm if np.isscalar(z_half_mm) else 0.0)); zoff = 0.0
        if z_half_mm is not None and not np.isscalar(z_half_mm):                                        # (z_lo, z_hi): one-sided / asymmetric beam, z AT THE FAR WALL relative to the detector mid-plane
            zlo, zhi = float(z_half_mm[0]), float(z_half_mm[1]); zoff = (zlo + zhi) / 2; zh = (zhi - zlo) / 2; zc = zc + zoff
        frames, fan, cone = [], 0.0, 0.0
        cu, cv = np.meshgrid([-nu * pu / 2, nu * pu / 2], [zoff - zh, zoff + zh], indexing="ij")
        for s in sources:
            lit = np.nonzero(G["view_of"][s] >= 0)[0]; y = C[lit].mean(0) - S[s]; y /= np.linalg.norm(y); x = np.cross(y, [0, 0, 1.0]); x /= np.linalg.norm(x); z = np.cross(x, y)
            P = C[lit][:, None, :] + cu.reshape(-1, 1)[None] * U[lit][:, None, :] + cv.reshape(-1, 1)[None] * np.array([0, 0, 1.0])[None, None, :] - S[s]
            fan = max(fan, np.abs(np.arctan2(P @ x, P @ y)).max()); cone = max(cone, (np.abs(P @ z) / (P @ y)).max()); frames.append(np.stack([x, y, z], axis=1))
        phi = 2 * np.degrees(fan) + 0.05; theta = 2 * np.degrees(np.arctan(cone * 1.01))
        coll = [(axis[0] - corner_mm[0]) / 10, (axis[1] - corner_mm[1]) / 10, -float(Rd.mean()) / 10, (zc - zh - corner_mm[2]) / 10, (zc + zh - corner_mm[2]) / 10]
        return dict(frames=frames, phi=phi, theta=theta, coll=coll, Rd=float(Rd.mean()), axis=axis, zc=zc, zh=zh)

    @staticmethod
    def accepted_solid_angle(g, frame, s_mm, n=1500):
        """solid angle [sr] of the directions MC-GPU accepts for one source (aperture box, flat-field rejection, far-wall z collimator): midpoint rule"""
        th, ph = np.radians(g["theta"]), np.radians(g["phi"]); c0 = np.cos(np.pi / 2 - th / 2)
        w = (np.arange(n) + 0.5) / n * 2 * c0 - c0; p = np.pi / 2 - ph / 2 + (np.arange(4 * n) + 0.5) / (4 * n) * ph; W, P = np.meshgrid(w, p, indexing="ij")
        st = np.sqrt(1 - W * W); dx, dy, dz = st * np.cos(P), st * np.sin(P), W; ok = np.abs(dz / (dy + 1e-7)) <= np.tan(th / 2)
        d = dx[..., None] * frame[:, 0] + dy[..., None] * frame[:, 1] + dz[..., None] * frame[:, 2]
        px, py = s_mm[0] - g["axis"][0], s_mm[1] - g["axis"][1]; a = d[..., 0] ** 2 + d[..., 1] ** 2; b = px * d[..., 0] + py * d[..., 1]; disc = b * b - a * (px * px + py * py - g["Rd"] ** 2)
        t = (-b + np.sqrt(np.maximum(disc, 0))) / a; zhit = s_mm[2] + t * d[..., 2]; ok &= (disc > 0) & (np.abs(zhit - g["zc"]) <= g["zh"])
        return float(ok.mean() * ph * 2 * c0)

    def _write_inputs(self, rd, G, g, sources, corner_mm, shape, d_mm, hist, seed, phantom, spectrum):
        with open(rd / "geom.bin", "wb") as f:
            f.write(struct.pack("<ii5f", len(sources), len(G["C"]), *g["coll"]))
            for i, s in enumerate(sources): f.write(np.r_[(G["S"][s] - corner_mm) / 10, g["frames"][i].ravel()].astype("<f4").tobytes())
            for k in range(len(G["C"])): f.write(np.r_[(G["C"][k] - corner_mm) / 10, G["N"][k], G["U"][k], G["V"][k], 0.0, 1.0e6].astype("<f4").tobytes())
        iso = (np.r_[g["axis"], g["zc"]] - corner_mm) / 10; Rs = float(np.linalg.norm(G["S"][sources][:, :2] - g["axis"], axis=1).mean()) / 10
        mats = "".join(f"{self.home}/MC-GPU_material_files/{m}__5-120keV.mcgpu.gz\n" for m, _ in TISSUES.values())
        (rd / "run.in").write_text(f"""#[SECTION SIMULATION CONFIG v.2009-05-12]
{int(hist):d}
{int(seed)}
0
128
150

#[SECTION FIXED MULTI-SOURCE RING v.2026-05-21]
{spectrum}
{iso[0]:.5f} {iso[1]:.5f} {iso[2]:.5f}
{len(sources)}
{Rs:.4f}
{iso[2]:.5f}
{g['phi']:.5f} {g['theta']:.5f}

#[SECTION FIXED MULTI-DETECTOR RING v.2026-05-20]
{rd / 'img'}
{len(G['C'])}
{g['Rd'] / 10:.4f}
{iso[2]:.5f}
{G['nu'] * G['pu'] / 10:.5f} {G['nv'] * G['pv'] / 10:.5f}
{G['nu']} {G['nv']}

#[SECTION CT SCAN TRAJECTORY v.2011-10-25]
1
1.0
 0.0 5000.0
{Rs:.4f}
 0.0

#[SECTION DOSE DEPOSITION v.2012-12-12]
NO
NO
{rd / 'img'}_dose.dat
1  {shape[0]}
1  {shape[1]}
1  {shape[2]}

#[SECTION VOXELIZED GEOMETRY FILE v.2009-11-30]
{phantom}

#[SECTION MATERIAL FILE LIST v.2009-11-30]
""" + mats)

    # ---------------------------------------------------------------- run
    def run(self, k, rho, M, b, views, pairs, e_keV, spectrum, histories=1e8, seed=1, sources=None, z_half_mm=None, hist_max=None, tag="run", device=None, keep_tally=True):
        """-> dict(rec=..., histories_per_source, omega [n_source] sr, detected, written, tally [panel, 4, n_v, n_u] eV per history (all sources), seconds)
        rec: src, panel, view (-1 if the pair is not lit), iu, iv, e [keV], nsc, e0 [keV], ray (bit mask), hit [n, 3] mm, vert [n, MAXV, 3] mm, ev [n, MAXV] keV"""
        device = device or rho.device; G = ring_panels(views, pairs); M = M.detach().cpu().double().numpy(); bb = b.detach().cpu().double().numpy()
        assert np.allclose(M, np.diag(np.diag(M))), "axis-aligned voxel grid expected"; d_mm = np.diag(M); corner = bb - d_mm / 2
        sources = list(range(len(G["S"]))) if sources is None else list(sources); rd = self.work / tag; rd.mkdir(parents=True, exist_ok=True); t0 = time.time()
        self.write_phantom(rd / "phantom.vox.gz", k, rho, d_mm); self.write_spectrum(rd / "spectrum.spc", e_keV, spectrum)
        out = dict(rec=None, detected=0, written=0, tally=0.0, omega=np.zeros(len(G["S"])), G=G, sources=sources); recs = []; n_hist = 0
        batches = [sources[i:i + MAX_SOURCES] for i in range(0, len(sources), MAX_SOURCES)]
        for ib, sb in enumerate(batches):
            g = self.geometry(G, sb, corner, z_half_mm); h = int(histories * len(sb) / len(sources)); cap = int(hist_max or min(max(2e6, 0.025 * h), 3e7))
            self._write_inputs(rd, G, g, sb, corner, k.shape, d_mm, h, seed + 7919 * ib, rd / "phantom.vox.gz", rd / "spectrum.spc")
            for i, s in enumerate(sb):                                                                           # geometry only: computed once per geometry, then reused
                key = (round(float(g["theta"]), 6), round(float(g["phi"]), 6), round(float(g["Rd"]), 4), round(float(g["zc"]), 4), round(float(g["zh"]), 4), np.asarray(g["axis"], np.float64).round(4).tobytes(), np.asarray(g["frames"][i], np.float64).round(7).tobytes(), np.asarray(G["S"][s], np.float64).round(4).tobytes())
                if key not in self._omega: self._omega[key] = self.accepted_solid_angle(g, g["frames"][i], G["S"][s], n=400)
                out["omega"][s] = self._omega[key]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(self.gpu), MCGPU_GEOM_FILE=str(rd / "geom.bin"), MCGPU_HIST_FILE=str(rd / "hist.bin"), MCGPU_HIST_MAX=str(cap), MCGPU_GRID_DUMP=str(rd / "tally.bin"))
            with open(rd / "log.txt", "w") as lf: r = subprocess.run([str(self.exe), str(rd / "run.in")], cwd=rd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            if r.returncode != 0 or not (rd / "hist.bin").exists(): raise RuntimeError(f"MC-GPU failed (rc {r.returncode}); see {rd / 'log.txt'}:\n" + (rd / "log.txt").read_text()[-1500:])
            for f in rd.glob("img_proj*"): f.unlink()
            with open(rd / "hist.bin", "rb") as f:
                mg, w, mv = struct.unpack("<3i", f.read(12)); nw, nd = struct.unpack("<2I", f.read(8)); nh = struct.unpack("<d", f.read(8))[0]; assert mg == MAGIC and w == HREC_W and mv == HREC_MAXV
                a = np.frombuffer(f.read(), "<f4").reshape(nw, HREC_W).copy()
            a[:, 0] = np.asarray(sb)[a[:, 0].astype(int)]; recs.append((a, nh / len(sb), nd / max(nw, 1))); out["detected"] += nd; out["written"] += nw; n_hist += nh
            if keep_tally:
                with open(rd / "tally.bin", "rb") as f:
                    ndet, ng, nx, ny = struct.unpack("<4i", f.read(16)); nh2 = struct.unpack("<d", f.read(8))[0]
                    out["tally"] = out["tally"] + np.frombuffer(f.read(ndet * 4 * nx * ny * 8), "<u8").reshape(ndet, 4, ny, nx) / 100.0      # eV summed (grid configuration 0)
        hps = np.array([r[1] for r in recs]); assert np.allclose(hps, hps[0], rtol=0.02); out["histories_per_source"] = float(hps.mean()); out["histories"] = n_hist
        out["tally"] = out["tally"] / out["histories_per_source"] if keep_tally else None
        a = torch.from_numpy(np.concatenate([r[0] for r in recs])).to(device); cm = torch.as_tensor(corner, dtype=torch.float32, device=device)
        src, pan = a[:, 0].long(), a[:, 1].long(); view_of = torch.as_tensor(G["view_of"], device=device)
        out["rec"] = dict(src=src, panel=pan, view=view_of[src, pan], iu=a[:, 2].long(), iv=a[:, 3].long(), e=a[:, 4] / 1e3, nsc=a[:, 5].long(), e0=a[:, 6] / 1e3, ray=a[:, 7].long(), state=a[:, 11].long(),
                          hit=a[:, 8:11] * 10 + cm, vert=a[:, 12:].reshape(-1, HREC_MAXV, 4)[:, :, :3] * 10 + cm, ev=a[:, 12:].reshape(-1, HREC_MAXV, 4)[:, :, 3] / 1e3)
        out["weight"] = float(np.mean([r[2] for r in recs]))             # > 1 if the log overflowed (records then stand for `weight` photons each)
        out["seconds"] = time.time() - t0; out["S"] = torch.as_tensor(G["S"], dtype=torch.float32, device=device)
        return out
