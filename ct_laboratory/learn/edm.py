"""EDM (Karras et al. 2022) preconditioning and training loss for pixel-domain CT denoisers.

Data units: u = HU / 1000 (air -1, water 0), so a noise level sigma corresponds to 1000 sigma HU.
    D(x; sigma) = c_skip x + c_out F(c_in x, c_noise, side(x, sigma))
"""
import torch, torch.nn as nn


class EDMDenoiser(nn.Module):
    def __init__(self, net, sigma_data=0.5, side=None):
        super().__init__(); self.net, self.sd, self.side = net, float(sigma_data), side       # side: callable (x_noisy, sigma) -> {level: features} or None

    def forward(self, x, sigma):
        s = sigma.view(-1, 1, 1, 1, 1).float(); sd = self.sd
        c_skip = sd ** 2 / (s ** 2 + sd ** 2); c_out = s * sd / (s ** 2 + sd ** 2).sqrt(); c_in = 1 / (s ** 2 + sd ** 2).sqrt(); c_noise = sigma.float().log() / 4
        feats = self.side(x, sigma) if self.side is not None else None
        return c_skip * x + c_out * self.net(c_in * x, c_noise, feats).float()


def edm_loss(D, x0, P_mean=-1.2, P_std=1.2, generator=None):
    """x0 [B, 1, ...] clean in u units.  Returns the weighted MSE (scalar) and the sigmas used."""
    B = x0.shape[0]; sigma = (torch.randn(B, device=x0.device, generator=generator) * P_std + P_mean).exp()
    n = torch.randn(x0.shape, device=x0.device, generator=generator); s = sigma.view(-1, 1, 1, 1, 1); sd = D.sd
    w = (s ** 2 + sd ** 2) / (s * sd) ** 2; out = D(x0 + s * n, sigma)
    return (w * (out - x0) ** 2).mean(), sigma
