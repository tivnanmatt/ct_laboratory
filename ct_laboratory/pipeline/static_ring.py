"""Uniform static-CT ring (rounded from Full Ring 1) with step-and-shoot acquisition, on VoxelProjector3D.

  sources    n_source equally spaced on a circle of radius source_radius
  detector   n_module flat modules (regular polygon) at module_radius, n_u x n_v pixels each
  each source lights the modules_per_source modules opposite it
  the table steps step_slices slices between rotations; one rotation sees a window of win_slices slices
Sources sit at z = 0.  Optional ring keys: module_z_offset (detector mid-plane, default 0 = coplanar) and z_center (centre of the slice window, default 0).
"""
import math
import torch
from ..tomography.staticct_projector_3d import build_uniform_static_3d_geometry
from ..tomography.voxel_projector_3d_module import VoxelProjector3D, views_from_module_orientations

RING = dict(source_radius=500.0, module_radius=400.0, n_module=72, n_u=32, n_v=32, pitch_u=1.0, pitch_v=1.0, modules_per_source=30)
SCAN = dict(dz=1.5, win_slices=20, step_slices=6)


def ring_views(n_source, ring=RING, device="cuda"):
    S, C, R, mask = build_uniform_static_3d_geometry(n_source=n_source, source_radius=ring["source_radius"], source_z_offset=0.0, n_module=ring["n_module"],
                                                    module_radius=ring["module_radius"], module_z_offset=float(ring.get("module_z_offset", 0.0)), modules_per_source=ring["modules_per_source"], device=torch.device("cpu"))
    return views_from_module_orientations(S, C, R, ring["pitch_u"], ring["pitch_v"], ring["n_u"], ring["n_v"], source_module_mask=mask, device=device)


def rotation_plan(n_z, scan=SCAN):
    """Windows [z0 + i * step, + win) whose centres run from slice 0 past the last slice."""
    z0 = -(scan["win_slices"] // 2)
    return z0, scan["step_slices"], math.ceil((n_z - 1) / scan["step_slices"]) + 1


class _RolledProjection(torch.autograd.Function):
    """y = A x through the fused rolled kernels; backward is the exact adjoint (rolled back projection)."""

    @staticmethod
    def forward(ctx, x, ring):
        ctx.ring = ring; return ring.P.forward_project_rolled(x.contiguous(), ring.n_rotation, z0=ring.z0, zstep=ring.step)

    @staticmethod
    def backward(ctx, g):
        return ctx.ring.back(g.contiguous()), None


class StepShootRing:
    """The same ring projector applied to a rolling window of slices.  Measurements [n_rotation, n_pix]."""

    def __init__(self, n_x, n_y, n_z, dx, dy, n_source, ring=RING, scan=SCAN, device="cuda", mask=None):
        M = torch.diag(torch.tensor([dx, dy, scan["dz"]], dtype=torch.float32))
        b = torch.tensor([-(n_x - 1) / 2 * dx, -(n_y - 1) / 2 * dy, -(scan["win_slices"] - 1) / 2 * scan["dz"] + float(ring.get("z_center", 0.0))], dtype=torch.float32)   # z_center: where the window sits in ring coordinates (axial source-detector offset)
        views, self.pairs = ring_views(n_source, ring, device)
        self.P = VoxelProjector3D(n_x, n_y, scan["win_slices"], M, b, views, device=device, backend="cuda", cache="column", voxel_mask=mask)
        self.n_x, self.n_y, self.n_z = n_x, n_y, n_z
        self.z0, self.step, self.n_rotation = rotation_plan(n_z, scan)
        self.shape = (self.n_rotation, self.P.n_pix)

    def fwd(self, x):
        """A x; differentiable (autograd backward = `back`) when x requires grad."""
        if torch.is_grad_enabled() and x.requires_grad: return _RolledProjection.apply(x, self)
        return self.P.forward_project_rolled(x, self.n_rotation, z0=self.z0, zstep=self.step)

    def back(self, y):
        out = torch.zeros((self.n_x, self.n_y, self.n_z), device=y.device, dtype=torch.float32)
        return self.P.back_project_rolled(y, out, z0=self.z0, zstep=self.step)
