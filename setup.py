# File: setup.py

import re
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

VERSION = re.search(r'__version__ = "([^"]+)"', open("ct_laboratory/_version.py").read()).group(1)

setup(
    name="ct_laboratory",
    version=VERSION,
    # include all areas (tomography, optimization, random_variable,
    # sparse_eigen_preconditioner, bayesian_estimation, physics.*)
    packages=find_packages(include=["ct_laboratory", "ct_laboratory.*"]),
    package_data={"ct_laboratory.workflow": ["server_bootstrap.sh", "pod_check.py"]},
    entry_points={"console_scripts": ["ctlab=ct_laboratory.workflow.cli:main"]},
    extras_require={"gpu": ["cupy-cuda12x"]},   # GPU eigensolver (SparseEigenDecomposition method="cupy_eigsh")
    ext_modules=[
        CUDAExtension(
            name="ct_laboratory._C",
            sources=[
                "src/bindings.cpp",
                "src/ct_projector_2d.cu",
                "src/ct_projector_3d.cu",
                "src/sf_projector_3d.cu",   # voxel-driven separable-footprint projector
            ],
            extra_compile_args={
                "cxx": ["-O2"],
                "nvcc": ["-O2", "--compiler-options", "-fPIC"]
            }
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
