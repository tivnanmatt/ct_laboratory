# Projects

Self-contained example projects built on `ct_laboratory`. Each folder holds its own scripts, a README that is the project page,
and a small set of example results. A project uses the package as a library and adds no code to it beyond what is reusable;
reusable parts live in the package (for example `ct_laboratory/pipeline/`).

| Project | What it does |
|---|---|
| [`lidc_static_ct_exposure_sweep`](lidc_static_ct_exposure_sweep/) | Low-dose lung nodule screening on simulated static CT: one LIDC-IDRI patient with radiologist ground truth, an exposure sweep, reconstruction, and three AI models (CT-CLIP, MONAI nodule detector, NV-Reason-CT) scored at every exposure |
| [`mc_scatter_settings`](mc_scatter_settings/) | One-patient pilot for the hybrid Monte Carlo scatter simulation: histories needed, smoothness-prior bandwidths, scatter spectrum model |

To add a project: make a folder here with a `README.md` (what it does, how to run it, what the outputs mean) and scripts that
run inside the `ct_laboratory` container. Keep data, model weights and reconstructed volumes out of the repository.
