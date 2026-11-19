"""GPU eigensolvers for SparseEigenDecomposition (optional dependency: ``pip install ct_laboratory[gpu]`` = cupy-cuda12x).

``cupy_eigsh``: CuPy's thick-restart Lanczos (``cupyx.scipy.sparse.linalg.eigsh``) on the matrix-free Gram operator.
The Lanczos basis, its re-orthogonalization and the Rayleigh-Ritz step all stay on the GPU (cupyx's host Ritz solve is
swapped for ``_gpu_solve_ritz``); the Gram matvec is the
same torch operator as the ARPACK path, handed between CuPy and torch zero-copy via DLPack.  Same interface and
outputs as ``eigsh`` (top-k eigenpairs of G = A^T A, descending).  A complex working dtype (SparseEigenDecomposition(dtype=
torch.complex64)) runs the same Lanczos on a complex Hermitian operator: complex basis, real projected matrix and eigenvalues.

Why: with ARPACK (scipy, host) every Lanczos step re-orthogonalizes against the whole basis on the CPU - measured
~100 ms per step at N = 131k on a shared 4090 host vs ~1.3 ms on the GPU - which dominated k = 1024 runs.
"""
from __future__ import annotations

import gc, time

import torch

from .sparse_eigen_decomposition import SparseEigenDecomposition

__all__ = ["cupy_available"]


def cupy_available() -> bool:
    try:
        import cupy  # noqa: F401
        return True
    except Exception:
        return False


def _gpu_solve_ritz(alpha, beta, beta_k, k, which):
    """GPU replacement for cupyx's ``_eigsh_solve_ritz``, which builds the (ncv x ncv) projected matrix and diagonalises it with
    numpy on the host.  At large k (ncv ~ 2k, e.g. 4863 at k = 2431) that is a multi-threaded dense eigh per restart that saturates
    every CPU core for minutes while the GPU idles (it hard-reset axis03 three times, 2026-10-13/14).  Same maths, cupy.linalg.eigh
    in float64 on the device."""
    import cupy as cp
    a = cp.asarray(alpha, dtype=cp.float64); b = cp.asarray(beta, dtype=cp.float64)
    t = cp.diag(a) + cp.diag(b[:-1], k=1) + cp.diag(b[:-1], k=-1)
    if beta_k is not None:
        bk = cp.asarray(beta_k, dtype=cp.float64); t[k, :k] = bk; t[:k, k] = bk
    w, s = cp.linalg.eigh(t)
    if which == "LA":
        idx = cp.argsort(w)[-k:]
    elif which == "LM":
        idx = cp.argsort(cp.abs(w))[-k:]
    elif which == "SA":
        idx = cp.argsort(w)[:k]
    else:
        raise ValueError(f"which={which!r} not supported")
    dt = cp.asarray(alpha).dtype
    return w[idx].astype(dt), s[:, idx].astype(dt)


def _solve_cupy_eigsh(self, gram, N, k, tol=1e-3, maxiter=5000, seed=42, ncv=None, verbose=False, use_tqdm=True, **_ignored):
    import cupy as cp
    from cupyx.scipy.sparse.linalg import LinearOperator, eigsh

    dev, dt = self.device_, self.dtype
    cdt, tdt = (cp.complex64, torch.complex64) if dt.is_complex else (cp.float32, torch.float32)   # complex Hermitian / real symmetric
    assert dev.type == "cuda", "cupy_eigsh needs the operator on a CUDA device"
    counter = {"n": 0}
    with cp.cuda.Device(dev.index or 0):
        def matvec(x):
            counter["n"] += 1
            # torch-owned copy of the input and an explicit sync on every device: CuPy and torch use different
            # streams, and the Gram may run on several GPUs (split projector); sharing buffers across them races
            xt = torch.from_dlpack(cp.ascontiguousarray(x.ravel().astype(cdt))).clone()
            cp.cuda.Device(dev.index or 0).synchronize()
            with torch.no_grad():
                gx = self._apply_gram(xt.to(dt)).detach().to(tdt).contiguous()
            for i in range(torch.cuda.device_count()):
                torch.cuda.synchronize(i)
            if verbose and (counter["n"] == 1 or counter["n"] % 250 == 0):
                print(f"  [cupy_eigsh] matvec {counter['n']}", flush=True)
            return cp.from_dlpack(gx).copy()

        op = LinearOperator((N, N), matvec=matvec, dtype=cdt)
        rs = cp.random.RandomState(int(seed) if seed is not None else None)
        v0 = rs.standard_normal(N, dtype=cp.float32)
        if dt.is_complex:
            v0 = (v0 + 1j * rs.standard_normal(N, dtype=cp.float32)).astype(cdt)
        ncv = ncv if ncv is not None else min(N - 1, max(20, 2 * k + 1))
        t0 = time.time()
        gc.collect(); torch.cuda.empty_cache()                                   # hand PyTorch's reserved-but-free blocks to the CuPy pool
        import cupyx.scipy.sparse.linalg._eigen as _eig                           # Rayleigh-Ritz on the GPU, not numpy on the host
        _host_ritz = _eig._eigsh_solve_ritz; _eig._eigsh_solve_ritz = _gpu_solve_ritz
        try:
            w, V = eigsh(op, k=k, which="LM", ncv=ncv, v0=v0, tol=tol, maxiter=maxiter, return_eigenvectors=True)
        finally:
            _eig._eigsh_solve_ritz = _host_ritz
        order = cp.argsort(w)[::-1]
        s2 = torch.from_dlpack(cp.ascontiguousarray(cp.clip(w[order].real, 0.0, None))).to(self.real_dtype).clone()
        Vt = torch.from_dlpack(cp.ascontiguousarray(V[:, order])).to(dt).clone()
        del w, V, order, v0, op; cp.get_default_memory_pool().free_all_blocks(); cp.get_default_pinned_memory_pool().free_all_blocks()   # release the Lanczos workspace (GBs) back to the device
    if verbose:
        print(f"  [cupy_eigsh] done in {counter['n']} matvecs, {time.time() - t0:.1f} s", flush=True)
    self.last_solver_stats = dict(matvecs=counter["n"], ncv=ncv)
    return s2, Vt


SparseEigenDecomposition.register_method("cupy_eigsh", _solve_cupy_eigsh)
