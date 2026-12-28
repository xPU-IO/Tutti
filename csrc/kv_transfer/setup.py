# SPDX-License-Identifier: Apache-2.0
import os

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# CoreX's clang needs the ivcore language selector on every .cu source;
# torch's CoreX path does not add it automatically.
_nvcc_args = ["-O3"]
if getattr(torch, "corex", False):
    _nvcc_args += ["-x", "ivcore"]

# torch selects the architectures of visible GPUs by default. For builds
# without a GPU, set TORCH_CUDA_ARCH_LIST explicitly for the deployment target.


def read_version():
    """版本唯一来源：仓库根 VERSION（与 CMake / 其余 Python 包共用）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "..", "VERSION")) as f:
        return f.read().strip()


setup(
    name="tutti-kv-transfer",
    version=read_version(),
    description=(
        "gather/scatter CUDA kernels for the Tutti vLLM connector "
        "(single_layer_kv_transfer ported from LMCache, Apache-2.0)"
    ),
    packages=["tutti_kv_transfer"],
    ext_modules=[
        CUDAExtension(
            "tutti_kv_transfer._native",
            sources=["src/mem_kernels.cu"],
            include_dirs=["csrc"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": _nvcc_args,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
    python_requires=">=3.10",
)
