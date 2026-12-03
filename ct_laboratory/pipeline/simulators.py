"""Measurement simulators: ConditionalRandomVariable p(y | x)."""
import math, torch
from ..random_variable.core import ConditionalRandomVariable
from .static_ring import StepShootRing, RING, SCAN


def hu_to_mu(hu, mu_water): return mu_water * (1.0 + hu.float() / 1000.0).clamp_min(0.0)
def mu_to_hu(mu, mu_water): return 1000.0 * (mu / mu_water - 1.0)


class StaticCTPoisson(ConditionalRandomVariable):
    """Step-and-shoot static-CT ring, mono-energetic, Poisson + electronic noise (no scatter, no beam hardening).

        mu = mu_water * max(0, 1 + HU / 1000)                                   [1/mm]
        N  ~ Poisson(I0 exp(-A mu)) + Normal(0, electronic_variance)             photons per pixel per source per rotation
        I0 = photons_per_mAs * mAs_per_rotation / n_source
        y  = -log(max(N, 0.5) / I0)                                              line integrals

    `mAs_per_rotation` is a list: one arm per dose.  The noise-free projection A mu is computed once per image
    (`expectation`) and reused for every dose.  `sample(given, dose_index, seed)` is reproducible.
    """

    def __init__(self, n_source=240, mAs_per_rotation=(16.0, 4.0, 1.0), photons_per_mAs=3.6e6, electronic_variance=7.5, mu_water=0.02, ring=None, scan=None):
        super().__init__()
        self.n_source = n_source; self.doses = [float(d) for d in mAs_per_rotation]; self.k_i0 = photons_per_mAs; self.sig2 = electronic_variance; self.mu_water = mu_water
        self.ring = {**RING, **(ring or {})}; self.scan = {**SCAN, **(scan or {})}

    def arm_names(self): return [f"mAs{d:g}" for d in self.doses]

    def expectation(self, given):
        """Noise-free line integrals [n_rotation, n_pix] of dict(image HU [X, Y, Z], spacing_mm)."""
        x, sp = given["image"], given["spacing_mm"]
        op = StepShootRing(x.shape[0], x.shape[1], x.shape[2], sp[0], sp[1], self.n_source, self.ring, self.scan, device=x.device)
        p = op.fwd(hu_to_mu(x, self.mu_water)); del op; torch.cuda.empty_cache(); return p

    def i0(self, dose_index): return self.k_i0 * self.doses[dose_index] / self.n_source

    def sample(self, given, dose_index=0, seed=0, expectation=None):
        p = self.expectation(given) if expectation is None else expectation; I0 = self.i0(dose_index)
        g = torch.Generator(device=p.device).manual_seed(int(seed))
        N = torch.poisson(I0 * torch.exp(-p), generator=g) + math.sqrt(self.sig2) * torch.randn(p.shape, device=p.device, generator=g)
        return -torch.log(N.clamp_min(0.5) / I0)

    def log_prob(self, y, given):
        raise NotImplementedError("log_prob of the Poisson + Gaussian compound model is not implemented")
