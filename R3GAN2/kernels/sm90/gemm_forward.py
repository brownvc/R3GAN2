# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm90/gemm_forward.py
"""SM90 (Hopper) fused FFN forward GEMMs (L1 / L1N / L3) with a FIXED configuration rule.

    from R3GAN2.kernels.sm90.gemm_forward import FFNForward
    ffn = FFNForward()                            # loads the extension (memoized)
    y = ffn.l1(x, w1, bias, slope=0.2)            # LeakyReLU(conv1x1(x) + bias)
    y = ffn.l1n(x, w1, bias, noise, scale, 0.2)   # + noise*scale (per-pixel x per-channel)
    y = ffn.l3(x, w3, residual)                   # conv1x1(x) + residual

x is NHWC bf16 [N,H,W,Cin]; weight is [Cout,Cin] bf16; bias/noise/scale fp32.  Output is NHWC bf16 [N,H,W,Cout].
CUTLASS SM90 collective GEMMs (TMA + WGMMA, warp-specialized cooperative / ping-pong schedules, persistent tile
scheduler) with EVT epilogues (gemm_forward_kernel.cuh); one generated translation unit per configuration.

Configuration: ``config_for(variant, M, N, K)`` is a complete deterministic rule over the admissible domain
(M >= 1, N and K multiples of 8), seeded by the H100 SXM measurement of 2026-09 (the
WINNERS map of the retired backend); there is no autotuning inside the training
path, no lookup table that can miss and no "first admissible config" fallback.  ``api.preflight`` evaluates the
rule for every declared block before step 1.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent

try:                                   # standalone use without PYTHONPATH
    from R3GAN2.kernels.common import kernel_cache_dir, load_kernel_extension
except ImportError:
    sys.path.insert(0, str(_HERE.parents[2]))   # repo root
    from R3GAN2.kernels.common import kernel_cache_dir, load_kernel_extension
from R3GAN2.kernels.errors import UnsupportedOperation

ARCH = "90a"
EXT_NAME = "gemm_forward_sm90"

# name -> (TileShape, ClusterShape, schedule): the configurations the rule can name (each is one generated TU).
#   cooperative: two consumer warp groups split a 128/256-row tile
#   pingpong:    one warp group per 64-row tile, two tiles in flight
# 2x1x1 / 4x1x1 clusters multicast B (the weight) across the M-neighbour CTAs (the K = 512 / 1024 GEMMs re-stream
# the L2-resident weight per M tile; the 4x1 form quarters that L2 -> smem traffic).
# Of the 14 configurations measured (incl. 8x1 / 2x2 clusters and 4x1 cooperative forms), none of the dropped ones
# won a measured cell.
CONFIGS = {
    "c128x128_1x1":  ("Shape<_128,_128,_64>",  "Shape<_1,_1,_1>", "Cooperative"),
    "c128x256_1x1":  ("Shape<_128,_256,_64>",  "Shape<_1,_1,_1>", "Cooperative"),
    "c128x256_2x1":  ("Shape<_128,_256,_64>",  "Shape<_2,_1,_1>", "Cooperative"),
    "c256x128_1x1":  ("Shape<_256,_128,_64>",  "Shape<_1,_1,_1>", "Cooperative"),
    "c256x128_2x1":  ("Shape<_256,_128,_64>",  "Shape<_2,_1,_1>", "Cooperative"),
    "p64x256_1x1":   ("Shape<_64,_256,_64>",   "Shape<_1,_1,_1>", "Pingpong"),
    "p64x256_2x1":   ("Shape<_64,_256,_64>",   "Shape<_2,_1,_1>", "Pingpong"),
    "p64x256_4x1":   ("Shape<_64,_256,_64>",   "Shape<_4,_1,_1>", "Pingpong"),
}
CONFIG_NAMES = tuple(CONFIGS)

# Configuration selection: a complete, deterministic rule over the supported domain, not a lookup
# table.  Every configuration serves every admissible (M, N, K) (the binding's TMA rules: N, K multiples of 8;
# M >= 1); the rule picks by variant, the WIDTH CLASS of the hidden operand (narrow: hidden < 2048, the 1x cells
# N/K = 1024/512 measured; wide: hidden >= 2048, the 3x cells 3072/1536) and the M band.  The bands are the
# geometric midpoints between the measured M values (narrow: 32768 .. 1048576 in powers of two; wide: 32768,
# 131072, 524288 = batch 512 at res 8 / 16 / 32); the winner of the nearest measured M seeds each band.  The
# H100 SXM measurements (us, x native) that seed the rule:
#   L1  narrow: 32768..524288 p64x256_2x1 (70 / 120 / 261 / 453 / 1030 us, x3.0-3.4); 1048576 c256x128_1x1 (1889)
#       wide:   32768 c128x256_1x1 (448); 131072 c128x256_2x1 (1859); 524288 c128x256_1x1 (7347)
#   L1N narrow: c256x128_1x1 at 32768 / 65536 / 131072 / 524288 / 1048576 (74 / 131 / 281 / 1104 / 2084);
#               262144 p64x256_2x1 (500)
#       wide:   32768 c128x256_2x1 (449); 131072 c256x128_1x1 (1819); 524288 c256x128_2x1 (7693)
#   L3  narrow: 32768 p64x256_1x1 (70); 65536 c128x128_1x1 (127); 131072 p64x256_4x1 (260); 262144 c128x128_1x1
#               (464); 524288 p64x256_4x1 (1001); 1048576 c128x128_1x1 (1909)
#       wide:   32768 c128x256_1x1 (445); 131072 c128x256_2x1 (1839); 524288 c256x128_1x1 (7444)
# The per-cell winners sit within 3-10 % of a bare cuBLAS matmul of the same shape; neighbours in the
# candidate set are within a few percent of each other, so a band boundary is a small effect either way.
_WIDE_HIDDEN = 2048
_RULE = {
    ("L1", False):  ((741455, "p64x256_2x1"), (None, "c256x128_1x1")),
    ("L1", True):   ((65536, "c128x256_1x1"), (262144, "c128x256_2x1"), (None, "c128x256_1x1")),
    ("L1N", False): ((185364, "c256x128_1x1"), (370728, "p64x256_2x1"), (None, "c256x128_1x1")),
    ("L1N", True):  ((65536, "c128x256_2x1"), (262144, "c256x128_1x1"), (None, "c256x128_2x1")),
    ("L3", False):  ((46341, "p64x256_1x1"), (92682, "c128x128_1x1"), (185364, "p64x256_4x1"),
                     (370728, "c128x128_1x1"), (741455, "p64x256_4x1"), (None, "c128x128_1x1")),
    ("L3", True):   ((65536, "c128x256_1x1"), (262144, "c128x256_2x1"), (None, "c256x128_1x1")),
}
_VARIANTS = ("L1", "L1N", "L3")


def config_for(variant: str, M: int, N: int, K: int) -> str:
    """The configuration of one GEMM (variant L1 / L1N / L3, M rows, N = Cout, K = Cin) by the rule above.  Raises
    UnsupportedOperation for an inadmissible key (unknown variant, M < 1, N or K not a multiple of 8) -- no
    substitute, no tuning."""
    variant = str(variant)
    if variant not in _VARIANTS:
        raise UnsupportedOperation(f"gemm_forward_sm90: unknown variant {variant!r} (L1 / L1N / L3)")
    M, N, K = int(M), int(N), int(K)
    if M < 1 or N < 8 or N % 8 or K < 8 or K % 8:
        raise UnsupportedOperation(f"gemm_forward_sm90: (M, N, K) = {(M, N, K)} is inadmissible: M >= 1, N and K "
                                   f"multiples of 8 (the TMA alignment of the 1x1 GEMMs)")
    hidden = N if variant in ("L1", "L1N") else K      # the block's hidden width: Cout of L1 / L1N, Cin of L3
    for bound, cfg in _RULE[(variant, hidden >= _WIDE_HIDDEN)]:
        if bound is None or M <= bound:
            return cfg
    raise AssertionError("unreachable")


_EXT = None            # (module, cfg names) memoized across FFNForward()


def _tu_source(name: str, tile: str, cluster: str, sched: str) -> str:
    return (f'#include "gemm_forward_kernel.cuh"\n'
            f"GEMM_FFN_SIG(gemm_ffn_{name}) {{ return run_gemm<{tile}, {cluster}, {sched}>"
            f"(input, weight, bias, noise, scale, leaky_slope, residual, out); }}\n")


def _binding_source(names) -> str:
    decl = ("torch::Tensor gemm_ffn_{s}(torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, "
            "c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<double>, "
            "c10::optional<torch::Tensor>, c10::optional<torch::Tensor>);")
    df = ('  m.def("{s}", &gemm_ffn_{s}, py::arg("input"), py::arg("weight"), py::arg("bias")=py::none(), '
          'py::arg("noise")=py::none(), py::arg("scale")=py::none(), py::arg("leaky_slope")=py::none(), '
          'py::arg("residual")=py::none(), py::arg("out")=py::none());')
    decls = "\n".join(decl.format(s=s) for s in names)
    defs = "\n".join(df.format(s=s) for s in names)
    return (f"#include <torch/extension.h>\nnamespace py = pybind11;\n{decls}\n"
            f"PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{\n{defs}\n}}\n")


def _load(build_dir: str | None = None, verbose=None, cutlass=None):
    """Lazy memoized extension: generated pybind binding + one generated TU per configuration, all built through
    the unified loader (content-addressed cache; arch via -gencode)."""
    global _EXT
    if _EXT is None:
        header = _HERE / "gemm_forward_kernel.cuh"
        if not header.is_file():
            raise RuntimeError(f"missing {header}")
        build_dir = (Path(build_dir).expanduser() if build_dir is not None
                     else kernel_cache_dir(EXT_NAME))
        names = list(CONFIGS)
        gen = {build_dir / "bind_gemm_forward.cu": _binding_source(names)}
        for n in names:
            gen[build_dir / f"gemm_forward_{n}.cu"] = _tu_source(n, *CONFIGS[n])
        mod = load_kernel_extension(
            EXT_NAME, list(gen.keys()), arch=ARCH,
            build_dir=build_dir,
            extra_cuda_cflags=["-DGEMM_BF16", "-DNDEBUG"],   # NDEBUG: device asserts are calls that serialize wgmma (ptxas C7510)
            extra_include_paths=[_HERE],
            gate_headers=[header],
            gen_sources=gen,
            cutlass_root=cutlass, verbose=verbose, tag="gemm_forward_sm90")
        used = {cfg for rule in _RULE.values() for _, cfg in rule}
        missing = sorted(used.symmetric_difference(names))
        if missing:
            raise RuntimeError(f"gemm_forward_sm90: compiled configurations differ from the reachable selection rule: {missing}")
        _EXT = (mod, names)
    return _EXT


class FFNForward:
    def __init__(self, cutlass=None, build_dir=None, verbose=False):
        import torch
        self.torch = torch
        self.mod, self.cfgs = _load(build_dir=build_dir, verbose=verbose or None, cutlass=cutlass)

    # -- dispatch ------------------------------------------------------------
    def _call(self, cfg, variant, x, w, bias, noise, scale, resid, slope, out=None):
        fn = getattr(self.mod, cfg)
        if variant == "L1":
            return fn(x, w, bias, None, None, slope, None, out)
        if variant == "L1N":
            return fn(x, w, bias, noise, scale, slope, None, out)
        return fn(x, w, None, None, None, None, resid, out)   # L3

    @staticmethod
    def _key(variant, x, w):
        return variant, int(x.shape[0] * x.shape[1] * x.shape[2]), int(w.shape[0]), int(w.shape[1])

    # -- public layers -------------------------------------------------------
    def l1(self, x, w, bias, slope=0.2, out=None):
        bias = bias.contiguous()
        cfg = config_for(*self._key("L1", x, w))
        return self._call(cfg, "L1", x, w, bias, None, None, None, slope, out)

    def l1n(self, x, w, bias, noise, scale, slope=0.2, out=None):
        bias, noise, scale = bias.contiguous(), noise.contiguous(), scale.contiguous()
        cfg = config_for(*self._key("L1N", x, w))
        return self._call(cfg, "L1N", x, w, bias, noise, scale, None, slope, out)

    def l3(self, x, w, residual, out=None):
        cfg = config_for(*self._key("L3", x, w))
        return self._call(cfg, "L3", x, w, None, None, None, residual, 0.0, out)
