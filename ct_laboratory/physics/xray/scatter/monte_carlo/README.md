# Monte Carlo object scatter (MC-GPU), differentiable

`MonteCarloScatterModel` is a scatter operator for `XraySystem` (same interface as `ConstantScatterModel`): it returns scattered photons
`[n_rays, n_exposures, n_energies]` that are added to the polyenergetic primary before the detector. The scatter comes from a photon
transport simulation of the actual object on the actual ring, run at low counts and regularised, and its gradient with respect to the
object is available through `torch.autograd`.

| file | content |
|---|---|
| `tissue.py` | HU (+ TotalSegmentator labels) -> material class and density per voxel; PE/CS basis images for the primary |
| `mcgpu_patch.py` | history-log patch and build of the fixed-ring MC-GPU v1.3 |
| `mcgpu.py` | writes the voxel, geometry and spectrum inputs from a `VoxelProjector3D` view table, runs MC-GPU, reads the photon log |
| `estimator.py` | low-count log -> smooth scatter field (smoothness prior, bandwidth by held-out Poisson likelihood) and scatter spectrum |
| `model.py` | `MonteCarloScatterModel`, the autograd function and the path-score back projection |

Demonstration: `studies/scatter_mc/` (one CT-RATE patient; comparison with the constant-scatter and constant-scatter-fraction models,
check of the MC primary against the deterministic primary, gradient against finite differences).

## One object for primary and scatter

Each voxel has one material class (air, lung, adipose, soft tissue, cartilage, bone; ICRU-44 / ICRP-110 compositions) and a mass density
chosen so that its attenuation at the reference energy (70 keV) reproduces the HU:

    rho_v = mu_water(E_ref) (1 + HU_v / 1000) / (mu / rho)_class(E_ref)

The class comes from HU thresholds; a TotalSegmentator label volume overrides them where it is more reliable (lung and airways, bone,
costal cartilage). The same (class, density) volume gives

* the primary: basis images `rho_v a_class,b` with `(mu / rho)_class(E) = sum_b a_class,b Q_b(E)` (photoelectric / Compton basis; the
  weighted fit residual is below 0.5 % for soft tissues and about 4 % for bone), projected with `VoxelProjector3D` and passed to
  `XraySystem` as `x_basis`;
* MC-GPU: material id and density per voxel, with the same emission spectrum after the filter.

## Forward

MC-GPU fires every source with equal probability. The beam is the fan that covers the lit modules, limited in z to the detector rows
(far-wall collimator). Every scattered photon that reaches a detector pixel is logged with its source, pixel, energy and scatter vertices.

    K[view, iu, iv]   scattered photons per emitted photon of the view's source (histogram of the log)
    field             = smooth(K)                       (estimator.py)
    shape[slot, E]    spectrum of the scatter by position on the lit arc, pooled over sources
    scatter[ray, E]   = N_emitted * field[ray] * shape[slot(ray), E]
    N_emitted         = photons per ray in air * accepted solid angle of the source / solid angle of the pixel

The prior is smoothness: for each source the lit modules are laid side by side along the arc, and the counts are averaged with a Gaussian
along source angle, arc position and row. The three widths are chosen by held-out Poisson likelihood from two halves of the log
(`ScatterFieldEstimator.select`). The estimator is linear in the counts.

Cost: about 2e8 photons per second on one RTX 5090. The scatter field of all sources of one rotation needs about 1e8 to 1e9 histories
(1 to 5 s of transport), compared with about 1e11 histories per mAs for a simulation that also draws the primary noise.

## Backward

The expected count of a detector bin is an integral over photon paths, `i = N * integral 1{path -> bin} P(path)`. Its derivative with
respect to a parameter is the same integral with the score `d log P / d theta` inside (Geva et al., Eqs. 19-21), so the paths simulated in the
forward run also estimate the gradient. With the class of a voxel fixed and the density `rho_v` as the parameter, all cross sections of the
voxel scale with `rho_v` and Geva's Eqs. 22-26 reduce to

    d log P(path) / d rho_v = n_scatter(path, v) / rho_v  -  sum_b (mu / rho)_class(v)(E_b) l_v,b

`n_scatter` counts the scatter events of the path in voxel v; `l_v,b` is the length of path segment b (source -> scatter -> ... -> detector)
in voxel v and `E_b` the photon energy on that segment. The backward pass therefore (1) reads the gradient of the loss at the bin of each
logged photon, (2) deposits it, divided by the density, at each scatter vertex, and (3) back-projects it along each path segment weighted by
the mass attenuation coefficient. The log of the forward call is reused; nothing is simulated again. The estimate is stochastic and unbiased
for the logged statistics. Photons with more than 8 scatter events (about 1 % in a chest) contribute to the forward field but not to the
gradient. Material class is not differentiated.

## Use

    from ct_laboratory.physics.xray.scatter.monte_carlo import TissueModel, MonteCarloScatterModel, MCGPU
    tissue = TissueModel(energies_keV); k, rho = tissue.classify(hu, labels, label_names)
    coef, _ = tissue.basis_coefficients(basis.Q.cpu().numpy(), weight=air_spectrum)
    x_basis = torch.stack([P.forward_project(img).reshape(-1) for img in tissue.basis_images(k, rho, coef)], 1)
    scatter = MonteCarloScatterModel(views, pairs, n_u, n_v, pitch_u, pitch_v, energies_keV, histories=2e8, mcgpu=MCGPU(home="/opt/mcgpu"))
    system = XraySystem(energies, basis, source, filter, blur, interaction, detector, scatter_op=scatter, target_counts=photons_per_ray)
    scatter.set_object(k, rho, M, b)            # rho may require grad
    q_mean, q_var = system.compute_q_stats(x_basis)

Rays are the projector's pixels in view order for one rotation; for a step-and-shoot scan, call once per table position with the shifted `b`.

## MC-GPU build

MC-GPU is public-domain FDA code. This module needs the fixed-ring build (several sources, several flat panels, explicit poses through
`MCGPU_GEOM_FILE`), which is not part of this repository. Given its source tree:

    python -m ct_laboratory.physics.xray.scatter.monte_carlo.mcgpu_patch /opt/mcgpu --build      # adds the history log, compiles with nvcc

`MCGPU_HOME` (default `/opt/mcgpu`) must contain `MC-GPU_v1.3.x` and `MC-GPU_material_files/`. The Docker image builds it when the source
tree is present in `third_party/mcgpu/` at build time.

## Limits

* One exposure spectrum per model (the scatter of a dual-kVp system needs one model per kVp).
* Scatter is added as photons per energy bin at normal-incidence detection; the oblique path of scattered photons in the scintillator is ignored.
* The gradient uses xraydb attenuation coefficients for the segment term; MC-GPU transports with PENELOPE tables (differences of about 1 %).
* The voxel file is rewritten and MC-GPU re-initialised on every run (about 10 s for 2.4 million voxels), which dominates low-count runs.

## References

* A. Geva, Y. Y. Schechner, Y. Chernyak, R. Gupta, "X-ray Computed Tomography Through Scatter", ECCV 2018 (path-score gradient of a Monte Carlo
  forward model with respect to voxel composition).
* I. Gkioulekas, A. Levin, T. Zickler, "An Evaluation of Computational Imaging Techniques for Heterogeneous Inverse Scattering", ECCV 2016
  (score-function derivative of path integrals, cited by Geva et al.).
* A. Badal, A. Badano, "Accelerating Monte Carlo simulations of photon transport in a voxelized geometry using a massively parallel graphics
  processing unit", Med. Phys. 36 (2009) 4878-4880 (MC-GPU; https://github.com/DIDSR/MCGPU).
* F. Salvat, J. M. Fernandez-Varea, J. Sempau, PENELOPE (interaction models used by MC-GPU).
* E. Woodcock et al., 1965 (delta tracking used by MC-GPU).
* J. Wasserthal et al., "TotalSegmentator: robust segmentation of 104 anatomic structures in CT images", Radiology: Artificial Intelligence 5 (2023).
* ICRU Report 44 (1989) and ICRP Publication 110 (2009) (tissue compositions).
