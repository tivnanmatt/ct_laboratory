# Monte Carlo scatter settings: how many histories, which smoothness prior, which spectrum model

One-patient pilot for the hybrid scatter simulation (deterministic polyenergetic primary + low-count MC-GPU scatter + smoothness prior,
`ct_laboratory.physics.xray.scatter.monte_carlo`). One CT-RATE patient (`valid_108_a_1`, 3 mm tissue model), one rotation of the study
ring at the centre of the volume, 200 sources, 120 kVp with 2.5 mm Al, 32-row modules, no anti-scatter grid.

    python pilot.py mc      --prep prep.pt --out OUT     60 runs of 1e9 histories (pools A / B) + low-count runs 2e7 ... 5e8, 4 seeds each
    python pilot.py analyze --out OUT                    convergence, bandwidth sweep, low-count error, scatter spectrum
    python pilot.py fbp     --out OUT                    ramp FBP of the reference and of every low-count estimate
    python figure.py        --out OUT

`prep.pt` comes from `studies/scatter_mc/demo.py prep`. MC-GPU (fixed-ring build with the history-log patch) must be at `$MCGPU_HOME`.
The error of an estimate is measured against an independent pool with an unbiased risk estimate (top of `pilot.py`), so no converged
reference is needed.

## Result (2026-12-10, one RTX 5090)

| Histories per rotation | Field error (% of mean, rms) | Line integral error (rms) | FBP error (HU rms) | Seconds per rotation |
|---|---|---|---|---|
| 2e7 | 6.9 | 0.012 | 5.3 | 11 |
| 2e8 | 4.5 | 0.008 | 2.7 | 12 |
| 1e9 | 3.7 | 0.007 | 1.8 | 34 |
| 2e10 | 1.9 | 0.003 | (reference) | 680 |

- Without smoothing the per-pixel error is 300 % at 2e8 and 30 % at 2e10 histories; 1 % per pixel would need 1.8e13 histories per rotation.
- No scatter in the model: 116 HU rms. A constant scatter level: 35 HU rms. Unsmoothed scatter at 2e8 histories: 352 HU rms.
- Best bandwidths at 2e7 to 2e8 histories: 7.2 degrees of source angle, 12 to 24 pixels along the arc, 16 pixels or constant along the rows.
  Held-out likelihood on the two halves of the low-count run itself picks nearly the same values (error within 0.3 points).
- Spectrum: mean scatter energy 54 keV at the ends of the lit arc, 60 keV at its centre, flat across rows. One spectrum for the whole
  detector: 3.4 % signal error, 3.3 HU rms and a 2.4 HU mean shift. One spectrum per arc position: 1.2 %, 1.0 HU, no shift.
- The FBP errors above 5e8 histories sit on the noise of the reference (about 1.5 HU) and are upper bounds.

Limits: one patient, one rotation at mid-chest, 3 mm tissue model, single-slice FBP, no beam-hardening correction, spectrum and
filtration not final, model not validated on measured data.

## Reconstruction with scatter inside the measurement model (one rotation)

    python recon_gate.py --prep prep.pt --out OUT          times each piece once (Monte Carlo run, path gradient, projector pair)
    python recon.py --prep prep.pt --runs OUT/runs.pt --out OUT2
    python figure_recon.py --out OUT2

Data: polyenergetic primary + the pooled high-count scatter, no noise. The model-based reconstructions fit a density image (3 mm, 12-slice
slab) by Gauss-Newton with Poisson weights; the tissue class of each voxel follows the current image by HU thresholds. In `poly_mc` the
scatter term is simulated from the current image with 2e8 histories, smoothed, and renewed every outer iteration (4 in total); outside the
slab the Monte Carlo object repeats the slab.

| Reconstruction | Soft tissue mean error (HU) | Soft tissue rms error (HU) | Seconds (RTX 4090) |
|---|---|---|---|
| Ramp FBP of -log(data) | -178 | 183 | 0.4 |
| Model-based, polyenergetic, no scatter term | -173 | 176 | 26 |
| Model-based, low-count Monte Carlo scatter inside the model | +4 | 15 | 82 (after the row above) |
| Model-based, true scatter given | 0 | 14 | 26 |

Timing pieces: Monte Carlo run 10.6 s, gradient along the logged paths 0.6 s, projector pair 0.03 s on the 3 mm slab and 0.17 s on the
512 x 512 x 20 trial grid. The likelihood gradient that goes through the scatter term is 12 % of the primary gradient in norm and nearly
parallel to it (cosine 0.90); the reconstruction above renews the scatter between Gauss-Newton solves and does not use that gradient.
Limits: same 3 mm grid for object and reconstruction, no noise, one rotation.
