# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm100/gemm_forward.py
"""SM100 fused FFN forward GEMMs (L1 / L1N / L3) with FIXED, measured configurations.

    from R3GAN2.kernels.sm100.gemm_forward import FFNForward
    ffn = FFNForward()                            # loads the extension (memoized)
    y = ffn.l1(x, w1, bias, slope=0.2)            # LeakyReLU(conv1x1(x) + bias)
    y = ffn.l1n(x, w1, bias, noise, scale, 0.2)   # + noise*scale (per-pixel x per-channel)
    y = ffn.l3(x, w3, residual)                   # conv1x1(x) + residual

x is NHWC bf16 [N,H,W,Cin]; weight is [Cout,Cin] bf16; bias/noise/scale fp32.  Output is NHWC bf16 [N,H,W,Cout].

Configuration: ``config_for(variant, M, N, K)`` is a complete deterministic rule over the admissible domain (M >= 1,
N and K multiples of 8), derived from the B200 measurement;
there is no autotuning inside the training path, no lookup table and no "first admissible config" fallback.
``api.preflight`` evaluates the rule for every declared block before step 1.
"""

import os
import re
import sys
from pathlib import Path

CONFIGS_CU = "gemm_forward_configs.cu"

_HERE = os.path.dirname(os.path.abspath(__file__))

try:                                   # standalone use without PYTHONPATH
    from R3GAN2.kernels.common import kernel_cache_dir, load_kernel_extension
except ImportError:
    sys.path.insert(0, str(Path(_HERE).parents[2]))   # repo root
    from R3GAN2.kernels.common import kernel_cache_dir, load_kernel_extension
from R3GAN2.kernels.errors import UnsupportedOperation

_EXT = None            # (module, cfg short names) memoized across FFNForward()

# Configuration selection: a complete, deterministic rule over the supported domain, not a lookup
# table.  The candidate configurations of gemm_forward_configs.cu are c1 (128x128, 1 SM), c2 (256x128, 2 SM),
# c4 (256x256, 2 SM) and its explicit-epilogue-subtile variants c4e32 / c4ve64 (bitwise the same mathematics).
# Every configuration serves every admissible (M, N, K) (the binding's TMA rules: N, K multiples of 8; M >= 1); the
# rule picks by variant and M from the B200 measurement of 2026-09-18 (every candidate timed at N/K = 3072/1536
# and 1536/3072, M = 64 .. 524288).  Other widths use the same rule: the tiles do not depend on N / K beyond the
# alignment rule.
#   L1 :  M <= 16384 -> c4      (158 vs c4e32 165 us at 16384; c1 / c2 are within 5 % below 512 rows)
#         M <= 262144 -> c4e32  (wins at 32768 .. 262144: 186 / 427 / 754 / 1565 us)
#         M >  262144 -> c4ve64 (3625 vs c2 3645, c4 4485 us at 524288)
#   L1N:  M <= 65536 -> c4e32   (187 / 429 us; c4ve64 165 vs 167 at 16384 -- within noise)
#         M <= 262144 -> c4     (872 vs c4e32 1005 us at 131072; 1887 vs c4ve64 1866 at 262144 -- within noise)
#         M >  262144 -> c2     (3661 vs c4 3731 us at 524288)
#   L3 :  c4e32 everywhere      (within 2 % of the best candidate at every M measured; best at 32768 .. 524288)
_RULE = {
    "L1":  ((16384, "c4"), (262144, "c4e32"), (None, "c4ve64")),
    "L1N": ((65536, "c4e32"), (262144, "c4"), (None, "c2")),
    "L3":  ((None, "c4e32"),),
}
# Narrow widths (N * K < 2^22, e.g. the 1024 x 512 / 512 x 1024 training blocks; B200 measurement of 2026-10-01,
# cin 512, hidden 1024, at M = 32768 / 131072 / 524288): c4ve64 wins or ties for L1
# (33.5 / 104.4 / 447.4 us vs the wide rule's 33.8 / 108.5 / 447.4) and L1N (36.9 / 112.8 / 527.5 vs 39.0 / 116.8 /
# 563.4 -- the wide rule's c2 at M > 262144 is 6.7 % slower here); L3 keeps c4e32 (best at every M).
_RULE_NARROW = {
    "L1":  ((None, "c4ve64"),),
    "L1N": ((None, "c4ve64"),),
    "L3":  ((None, "c4e32"),),
}
_WIDE_NK = 1 << 22
CONFIG_NAMES = ("c2", "c4", "c4e32", "c4ve64")


def config_for(variant: str, M: int, N: int, K: int) -> str:
    """The configuration of one GEMM (variant L1 / L1N / L3, M rows, N = Cout, K = Cin) by the rule above (the
    wide table at N * K >= 2^22, the narrow table below it).  Raises
    UnsupportedOperation for an inadmissible key (unknown variant, M < 1, N or K not a multiple of 8) -- no
    substitute, no tuning."""
    M, N, K = int(M), int(N), int(K)
    rule = (_RULE if N * K >= _WIDE_NK else _RULE_NARROW).get(str(variant))
    if rule is None:
        raise UnsupportedOperation(f"gemm_forward: unknown variant {variant!r} (L1 / L1N / L3)")
    if M < 1 or N < 8 or N % 8 or K < 8 or K % 8:
        raise UnsupportedOperation(f"gemm_forward: (M, N, K) = {(M, N, K)} is inadmissible: M >= 1, N and K multiples "
                                   f"of 8 (the TMA alignment of the 1x1 GEMMs)")
    for bound, cfg in rule:
        if bound is None or M <= bound:
            return cfg
    raise AssertionError("unreachable")


def _scan_configs(cu: str):
    syms = re.findall(r"GEMM_FFN_SIG\(\s*(\w+)\s*\)\s*\{", open(cu).read())
    if not syms:
        raise RuntimeError(f"no GEMM_FFN_SIG(...) definitions in {cu}")
    return [(s, s.replace("gemm_ffn_", "")) for s in syms]


def _load(src_dir: str | None = None, build_dir: str | None = None, verbose=None, cutlass=None):
    """Lazy memoized extension: generated pybind binding + configs TU through the unified loader."""
    global _EXT
    if _EXT is None:
        src_dir = src_dir or _HERE
        cu = os.path.join(src_dir, CONFIGS_CU)
        if not os.path.isfile(cu):
            raise RuntimeError(f"missing {CONFIGS_CU} in {src_dir}")
        pairs = _scan_configs(cu)
        name = "gemm_forward_sm100"
        build_dir = (Path(build_dir).expanduser() if build_dir is not None else kernel_cache_dir(name))
        bind = build_dir / "bind_gemm_forward.cu"
        cuh = os.path.join(src_dir, "gemm_forward_kernel.cuh")
        mod = load_kernel_extension(
            name, [bind, cu], arch="100a",
            build_dir=build_dir,
            extra_cuda_cflags=["-DGEMM_BF16"],   # (R3GAN2_L1N_FMA=1 in gemm_forward_kernel.cuh: the fma(noise, scale, acc + bias) research form, measured no gain)
            gate_headers=[cuh] if os.path.isfile(cuh) else [],
            gen_sources={bind: FFNForward._binding(pairs)},
            cutlass_root=cutlass, verbose=verbose, tag="gemm_forward")
        names = [sh for _, sh in pairs]
        used = {cfg for table in (_RULE, _RULE_NARROW) for rule in table.values() for _, cfg in rule}
        missing = sorted(used.symmetric_difference(names))
        if missing:
            raise RuntimeError(f"gemm_forward: the selection rule names configurations that {CONFIGS_CU} does not define: {missing}")
        _EXT = (mod, names)
    return _EXT


class FFNForward:
    def __init__(self, cutlass=None, src_dir=None, build_dir=None, verbose=False):
        import torch
        self.torch = torch
        self.mod, self.cfgs = _load(src_dir=src_dir, build_dir=build_dir, verbose=verbose or None, cutlass=cutlass)

    @staticmethod
    def _binding(pairs):
        """The generated pybind TU: every config entry with the optional ``sidecar`` operand (the L1 / L1N sign
        sidecar, uint8 [Cout/64][M][8]; L3 rejects it)."""
        decl = ("torch::Tensor {s}(torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, "
                "c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<double>, "
                "c10::optional<torch::Tensor>, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>);")
        df = ('  m.def("{sh}", [](torch::Tensor i, torch::Tensor w, c10::optional<torch::Tensor> b, '
              'c10::optional<torch::Tensor> n, c10::optional<torch::Tensor> s, c10::optional<double> a, '
              'c10::optional<torch::Tensor> r, c10::optional<torch::Tensor> o, c10::optional<torch::Tensor> sc) '
              '{{ return {s}(i, w, b, n, s, a, r, o, sc); }}, '
              'py::arg("input"), py::arg("weight"), py::arg("bias")=py::none(), '
              'py::arg("noise")=py::none(), py::arg("scale")=py::none(), py::arg("leaky_slope")=py::none(), '
              'py::arg("residual")=py::none(), py::arg("out")=py::none(), py::arg("sidecar")=py::none());')
        decls = "\n".join(decl.format(s=s) for s, _ in pairs)
        defs = "\n".join(df.format(s=s, sh=sh) for s, sh in pairs)
        return (f"#include <torch/extension.h>\nnamespace py = pybind11;\n{decls}\n"
                f"PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{\n{defs}\n}}\n")

    # -- dispatch ------------------------------------------------------------
    def _call(self, cfg, variant, x, w, bias, noise, scale, resid, slope, out=None, sidecar=None):
        fn = getattr(self.mod, cfg)
        if variant == "L1":
            return fn(x, w, bias, None, None, slope, None, out, sidecar)
        if variant == "L1N":
            return fn(x, w, bias, noise, scale, slope, None, out, sidecar)
        return fn(x, w, None, None, None, None, resid, out, None)   # L3

    @staticmethod
    def _key(variant, x, w):
        return variant, int(x.shape[0] * x.shape[1] * x.shape[2]), int(w.shape[0]), int(w.shape[1])

    # -- public layers -------------------------------------------------------
    def l1(self, x, w, bias, slope=0.2, out=None, sidecar=None):
        """``sidecar``: optional uint8 [Cout/64][M][8] receiving the sign bits of the output (the grouped conv's
        sign sidecar; sm100/grouped_conv.register_sign_mask)."""
        bias = bias.contiguous()
        cfg = config_for(*self._key("L1", x, w))
        return self._call(cfg, "L1", x, w, bias, None, None, None, slope, out, sidecar)

    def l1n(self, x, w, bias, noise, scale, slope=0.2, out=None, sidecar=None):
        bias, noise, scale = bias.contiguous(), noise.contiguous(), scale.contiguous()
        cfg = config_for(*self._key("L1N", x, w))
        return self._call(cfg, "L1N", x, w, bias, noise, scale, None, slope, out, sidecar)

    def l3(self, x, w, residual, out=None):
        cfg = config_for(*self._key("L3", x, w))
        return self._call(cfg, "L3", x, w, None, None, None, residual, 0.0, out)
