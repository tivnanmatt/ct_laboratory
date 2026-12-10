"""Voxel tissue model: HU (+ optional TotalSegmentator labels) -> material class and mass density -> attenuation spectrum.

Each voxel gets ONE material class (elemental composition, ICRU-44) and a mass density chosen so that its linear attenuation at
the reference energy reproduces the HU:      rho = mu_water(E_ref) (1 + HU / 1000) / (mu / rho)_class(E_ref).
The same (class, density) volume feeds
  * the polyenergetic primary: basis images x_b = rho * a_class,b with (mu / rho)_class(E) ~ sum_b a_class,b Q_b(E)  (PE / CS basis), and
  * MC-GPU (material id + density per voxel), so primary and scatter see the same object.

Class rule (HU thresholds; a segmentation only overrides them where it knows better):
    air  HU < -950 | lung -950..-200 | adipose -200..-20 | soft tissue -20..150 | bone >= 150
    segmentation: lung labels -> lung below -200 HU (airways and emphysema stay lung, not air); bone labels -> bone above 100 HU;
                  cartilage labels -> cartilage; anything >= 150 HU inside the body but outside bone labels stays bone-like (calcification).
"""
import numpy as np, torch

# name: (MC-GPU material file stem, ICRU-44 composition by mass)
TISSUES = {
    "air":         ("air",                 {"N": 0.755268, "O": 0.231781, "Ar": 0.012827, "C": 0.000124}),
    "lung":        ("lung_ICRP110",        {"H": 0.103, "C": 0.105, "N": 0.031, "O": 0.749, "Na": 0.002, "P": 0.002, "S": 0.003, "Cl": 0.003, "K": 0.002}),
    "adipose":     ("adipose_ICRP110",     {"H": 0.114, "C": 0.598, "N": 0.007, "O": 0.278, "Na": 0.001, "S": 0.001, "Cl": 0.001}),
    "soft_tissue": ("soft_tissue_ICRP110", {"H": 0.102, "C": 0.143, "N": 0.034, "O": 0.708, "Na": 0.002, "P": 0.003, "S": 0.003, "Cl": 0.002, "K": 0.003}),
    "cartilage":   ("cartilage_ICRP110",   {"H": 0.096, "C": 0.099, "N": 0.022, "O": 0.744, "Na": 0.005, "P": 0.022, "S": 0.009, "Cl": 0.003}),
    "bone":        ("bone_ICRP110",        {"H": 0.034, "C": 0.155, "N": 0.042, "O": 0.435, "Na": 0.001, "Mg": 0.002, "P": 0.103, "S": 0.003, "Ca": 0.225}),
    "water":       ("water",               {"H": 0.111894, "O": 0.888106}),                        # phantoms only: classify() never assigns it
}
NAMES = list(TISSUES)
# TotalSegmentator (task "total", v2) label names
LUNG_LABELS = ("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right", "trachea")
BONE_PREFIX = ("vertebrae_", "rib_", "sternum", "scapula_", "clavicula_", "humerus_", "sacrum", "hip_", "femur_", "skull")
CARTILAGE_LABELS = ("costal_cartilages",)


class TissueModel:
    def __init__(self, energies_keV, e_ref_keV=70.0, mu_water_ref=None):
        """energies_keV: the spectral grid of the x-ray system.  e_ref_keV: energy at which the HU are taken to hold (about the
        effective energy of a 120 kVp clinical scan)."""
        from ct_laboratory.physics.xray.materials.mu_utils import get_mu
        self.E = np.asarray(energies_keV, dtype=np.float64); self.e_ref = float(e_ref_keV)
        self.mu_rho = np.stack([get_mu(c, self.E * 1e3, 1.0) for _, c in TISSUES.values()])                 # [class, E]  mm^-1 per g/cm^3
        self.mu_rho_ref = np.array([float(get_mu(c, self.e_ref * 1e3, 1.0)) for _, c in TISSUES.values()])
        self.mu_w_ref = float(get_mu({"H": 0.111894, "O": 0.888106}, self.e_ref * 1e3, 1.0)) if mu_water_ref is None else mu_water_ref

    def classify(self, hu, labels=None, label_names=None):
        """hu [X, Y, Z] tensor -> (class index [X, Y, Z] uint8, density g/cm^3 [X, Y, Z] float32).  labels: integer TotalSegmentator
        volume on the same grid, label_names: {id: name}."""
        hu = hu.float(); k = torch.full(hu.shape, NAMES.index("soft_tissue"), dtype=torch.uint8, device=hu.device)
        k[hu < -20] = NAMES.index("adipose"); k[hu < -200] = NAMES.index("lung"); k[hu < -950] = NAMES.index("air"); k[hu >= 150] = NAMES.index("bone")
        if labels is not None:
            ids = lambda pred: torch.tensor([i for i, n in label_names.items() if pred(n)], device=hu.device)
            lung = torch.isin(labels, ids(lambda n: n in LUNG_LABELS)); bone = torch.isin(labels, ids(lambda n: n.startswith(BONE_PREFIX))); cart = torch.isin(labels, ids(lambda n: n in CARTILAGE_LABELS))
            k[lung & (hu < -200)] = NAMES.index("lung"); k[bone & (hu >= 100)] = NAMES.index("bone"); k[cart & (hu >= -20) & (hu < 150)] = NAMES.index("cartilage")
        mr = torch.as_tensor(self.mu_rho_ref, dtype=torch.float32, device=hu.device)[k.long()]
        rho = (self.mu_w_ref * (1.0 + hu / 1000.0).clamp_min(0.0) / mr).clamp_min(0.0012)
        return k, rho

    def basis_coefficients(self, Q, weight=None):
        """Least-squares coefficients a [class, basis] of (mu / rho)_class(E) on the basis spectra Q [E, basis] (mm^-1), weighted by `weight` [E]
        (e.g. the filtered spectrum).  Also returns the relative RMS residual per class."""
        Q = np.asarray(Q, dtype=np.float64); w = np.ones(len(self.E)) if weight is None else np.asarray(weight, dtype=np.float64)
        sw = np.sqrt(w / w.sum())[:, None]; a = np.linalg.lstsq(Q * sw, (self.mu_rho.T * sw), rcond=None)[0].T
        res = np.sqrt((((a @ Q.T - self.mu_rho) * sw.T) ** 2).sum(1) / ((self.mu_rho * sw.T) ** 2).sum(1))
        return a, res

    def basis_images(self, k, rho, a):
        """-> [basis, X, Y, Z] float32 images whose line integrals (mm) are the basis line integrals x_basis of `XraySystem`"""
        at = torch.as_tensor(a, dtype=torch.float32, device=rho.device)
        return torch.stack([rho * at[:, b][k.long()] for b in range(at.shape[1])])

    def mu_at(self, k, rho, e_keV):
        """linear attenuation [1/mm] at one energy (for checks)"""
        j = int(np.argmin(np.abs(self.E - e_keV))); return rho * torch.as_tensor(self.mu_rho[:, j], dtype=torch.float32, device=rho.device)[k.long()]
