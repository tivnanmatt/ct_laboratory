"""SparseEigenDecomposition on real symmetric and complex Hermitian operators: every solver against a dense eigh.

Run:  python python_examples/test_sparse_eigen_complex.py   (cupy_eigsh needs a CUDA device + cupy)
Checks, for dtype float32 and complex64: top-k eigenvalues, eigenvector residuals |G v - lambda v| / lambda_1, orthonormality V^H V = I,
and the image preconditioner P (P^2 = V (S^-2 - s_min^-2) V^H + s_min^-2 I) against the dense formula.
"""
import torch
from ct_laboratory.sparse_eigen_preconditioner import SparseEigenDecomposition
try:
    from ct_laboratory.sparse_eigen_preconditioner import gpu_solvers
    HAVE_CUPY = gpu_solvers.cupy_available() and torch.cuda.is_available()
except Exception:                                                        # noqa: BLE001
    HAVE_CUPY = False


def operator(n, dtype, dev, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed); B = torch.randn(n, n, dtype=dtype, generator=g).to(dev)
    Q, _ = torch.linalg.qr(B); lam = torch.linspace(1.0, 0.02, n, device=dev) ** 2
    H = (Q * lam.to(dtype)) @ Q.mH; return 0.5 * (H + H.mH), lam


def run(dtype, method, n=600, k=24, dev="cpu", **kw):
    H, lam = operator(n, dtype, dev)
    dec = SparseEigenDecomposition(gram=lambda x: H @ x, k=k, volume_shape=(n,), dtype=dtype, device=torch.device(dev))
    dec.compute_weights(method=method, compute_projection_basis=False, use_tqdm=False, **kw)
    V, ev = dec.v, dec.eigenvalues; assert V.dtype == dtype and not ev.is_complex(), (V.dtype, ev.dtype)
    e_val = float((ev - lam[:k]).abs().max() / lam[0]); e_res = float((H @ V - V * ev.to(dtype)).norm(dim=0).max() / lam[0])
    e_orth = float((V.mH @ V - torch.eye(k, dtype=dtype, device=dev)).abs().max())
    P = dec.to_image_preconditioner(); x = torch.randn(n, dtype=dtype, device=dev)
    F = V @ ((1 / ev - 1 / ev[-1]).to(dtype)[:, None] * V.mH) + torch.eye(n, dtype=dtype, device=dev) / ev[-1]
    e_pre = float((P(P(x)) - F @ x).norm() / (F @ x).norm()); e_inv = float((P.inverse(P(x)) - x).norm() / x.norm())
    ok = e_val < 2e-3 and e_res < 2e-2 and e_orth < 1e-3 and e_pre < 1e-3 and e_inv < 1e-3
    print(f"{'ok  ' if ok else 'FAIL'} {str(dtype):16s} {method:10s} {dev:6s} eigenvalues {e_val:.1e}  residual {e_res:.1e}  orthonormality {e_orth:.1e}  preconditioner {e_pre:.1e}  inverse {e_inv:.1e}")
    return ok


if __name__ == "__main__":
    ok = True
    for dt in (torch.float32, torch.complex64):
        ok &= run(dt, "subspace", n_iters=200, tol=1e-9, seed=0, oversample=24)
        ok &= run(dt, "eigsh", tol=1e-6)
        if HAVE_CUPY: ok &= run(dt, "cupy_eigsh", dev="cuda:0", tol=1e-6)
    print("ALL OK" if ok else "FAILED"); raise SystemExit(0 if ok else 1)
