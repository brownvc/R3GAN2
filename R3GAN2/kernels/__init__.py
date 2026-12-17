# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels: the fused feed-forward block and the shared per-op kernels of the R3GAN2 training workload behind
# an explicit, model-independent API (general constraints, no fallbacks, instance installation).
#     from R3GAN2.kernels import api as K
from . import api  # noqa: F401
from .errors import UnsupportedOperation  # noqa: F401


def install_kernels(G, D, *, vjp_recompute=False, g_batch_gpu=None, d_batch_gpu=None):
    """Install kernels on supplied models without importing models in the numerical API."""
    from .install import install_kernels as install
    return install(G, D, vjp_recompute=vjp_recompute, g_batch_gpu=g_batch_gpu, d_batch_gpu=d_batch_gpu)


