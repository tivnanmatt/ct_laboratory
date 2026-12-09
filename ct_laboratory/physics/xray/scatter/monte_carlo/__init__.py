"""Monte Carlo object scatter (MC-GPU) for the static-CT ring: tissue model from HU (+ segmentation), low-count MC-GPU runs,
a smoothness-prior estimator of the scatter field, and a scatter operator for `XraySystem`.  See README.md."""
from .tissue import TissueModel, TISSUES
from .mcgpu import MCGPU, ring_panels
from .estimator import ScatterFieldEstimator
from .model import MonteCarloScatterModel
