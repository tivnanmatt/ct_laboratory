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
