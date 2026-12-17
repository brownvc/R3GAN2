# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The build target of an sm8x package: the ONE record that parameterizes the shared sm89
implementation modules for a compute capability.

The sm89 (Ada), sm86 (GA102) and sm80 (GA100) packages run the SAME kernel sources (sm89/gconv_kernel.cu,
sm89/gemm_ffn_kernel.cu); what differs per package is the nvcc target, the resource macros the kernel TU compiles
with (they feed ``__launch_bounds__`` -- the register budget -- and every ``can()`` check, so a wrong value is a
silent spill or a false refusal) and the selection rules seeded by that hardware's measurements.  Each package's
``__init__`` constructs its own ``Target`` and its four operation modules bind to it; nothing is process-global:
the extension handles are memoized per target (``sm89/build.py``), so one process may hold an L40S and an A6000.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Target:
    arch: str                # the package name: "sm89" / "sm86" / "sm80"
    cc: tuple                # the EXACT compute capability the package serves, (major, minor)
    ext_arch: str            # the nvcc target ("89" -> -gencode=arch=compute_89,code=sm_89)
    smem_sm_kb: int          # shared memory per SM (KB): GC_SMEM_SM_KB -> occupancy -> __launch_bounds__
    smem_block_kb: int       # the per-block opt-in limit (KB): GC_SMEM_BLOCK_KB -> which configurations exist / can()
    max_threads_sm: int      # threads per SM: GC_MAX_THREADS_SM -> occupancy
    hardware_verified: bool  # False = built blind (contract.HARDWARE_UNVERIFIED); reported, never claimed passing

    @property
    def smem_block_bytes(self) -> int:
        return self.smem_block_kb * 1024

    def cuda_flags(self) -> list:
        """The nvcc flags of both extensions of this target.  -DNDEBUG: CUTLASS device asserts otherwise stay
        compiled into the mainloops / epilogues (on sm80-class code they cost instructions and registers); the
        GC_* macros are the per-SM resource limits of the target (gconv_kernel.cu; the GEMM TU reads
        GC_SMEM_BLOCK_KB to decide which tiles it instantiates)."""
        return ["-DNDEBUG", f"-DR3GAN2_SM8X_TARGET={self.ext_arch}",
                f"-DGC_SMEM_SM_KB={int(self.smem_sm_kb)}",
                f"-DGC_SMEM_BLOCK_KB={int(self.smem_block_kb)}",
                f"-DGC_MAX_THREADS_SM={int(self.max_threads_sm)}"]

    def label(self) -> str:
        return f"{self.arch} (cc {self.cc[0]}.{self.cc[1]}, sm_{self.ext_arch})"


# Resource facts per target (the CUDA occupancy tables; the values the kernels were built and, where hardware
# exists, certified with):
#   GA10x / AD10x (sm_86, sm_89): 100 KB smem per SM, 99 KB per block opt-in, 1536 threads per SM
#   GA100 (sm_80):                164 KB smem per SM, 163 KB per block opt-in, 2048 threads per SM
GA10X_SMEM_SM_KB, GA10X_SMEM_BLOCK_KB, GA10X_MAX_THREADS_SM = 100, 99, 1536
GA100_SMEM_SM_KB, GA100_SMEM_BLOCK_KB, GA100_MAX_THREADS_SM = 164, 163, 2048
