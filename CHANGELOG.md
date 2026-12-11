# Changelog

Versions follow `ct_laboratory/_version.py` (see "Version" in README.md). Newest first.

## 0.2.0 (unreleased)
- **CUDA kernels: fire-and-forget adds use PTX `red` explicitly (`ctlab_red_add`).** nvcc 12.8 compiles `atomicAdd` with an unused result to
  `atom` instead of `red`, and ptxas then puts YIELDs in the surrounding loops: the fused SF forward projection ran 3.7x slower on images built
  with CUDA 12.8 (e.g. `:generative`), 21.6 -> 5.9 s on an RTX 4090 (Kyoto rolling window, 512x512x320, 129 rotations). Rebuild to get it.
- Fused SF kernels: `VoxelProjector3D.fused_layout = "back_interleaved"` (back projection reads a rotation-interleaved sinogram, 4 rotations
  per vector load: 2.4 -> 1.55 s), plus `"interleaved"`, `back_dtype = torch.float16` and `fused_threads` (no gain measured). All off by default.
- Version tracking: `ct_laboratory/_version.py` (`__version__`, `version_info()`), `make version`, `make docker` tags the image with the version.
- README: install and develop with the Docker image.

## 0.1.0
- First tracked version: the state of `main` at b57dfe7 (2026-12-11). Earlier history is in git only.
