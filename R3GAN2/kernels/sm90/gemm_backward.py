# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

# R3GAN2/kernels/sm90/gemm_backward.py
"""SM90 (Hopper) FFN 1x1 backward GEMM: dx with the fused residual / slope epilogue (CUTLASS TMA + WGMMA,
gemm_backward_kernel.cuh; one generated TU per configuration).  The dW GEMMs are cuBLAS, bf16 in / fp32 out
(ops/cublas_1x1.mm_wgrad), as on every architecture.

    dx(dY, W, residual=None, act=None):  dX = dY @ W (+ residual | * slope(act)) -- exactly ONE of the two
    epilogues; dY NHWC bf16 [N, H, W, Cout], W bf16 [Cout, Cin] as-stored (RowMajor B), residual / act NHWC bf16
    [N, H, W, Cin].  The slope epilogue reads the SIGN BIT of the bf16 activation with
    the COMPILE-TIME alpha DX_LEAKY_SLOPE = 0.2 (contract.FIXED_ALPHA; contract.ffn_capability refuses any other
    block slope before a launch).  A call with neither epilogue raises: the plain product is not a block route.

Configuration: ``tile_for`` is a complete deterministic rule over the admissible domain (M >= 1; N and K
multiples of 8 when given).  The architecture interface names it ``tile_for(M)``; on this architecture the measured
winners depend on the epilogue and on the width class as much as on M, so the rule takes the whole dx geometry as
OPTIONAL keyword arguments -- ``tile_for(M, N=None, K=None, epilogue=None)`` -- and ``FFNBackward.dx`` always
passes all four.  The one-argument form (what api.preflight calls to check a descriptor's M) answers for the
residual epilogue at the narrow width class; the rule is deterministic in every form.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import torch

_HERE = Path(__file__).resolve().parent
try:                                   # standalone use without PYTHONPATH
    from R3GAN2.kernels.common import kernel_cache_dir, load_kernel_extension
except ImportError:
    sys.path.insert(0, str(_HERE.parents[2]))   # repo root
    from R3GAN2.kernels.common import kernel_cache_dir, load_kernel_extension
from R3GAN2.kernels.errors import UnsupportedOperation

ARCH = "90a"
EXT_NAME = "gemm_backward_sm90"

# name -> (TileShape, ClusterShape, schedule); see gemm_forward.CONFIGS.  Of the 14 configurations measured, the
# ones below are those the rule names.
DX_CONFIGS = {
    "c128x128_1x1":  ("Shape<_128,_128,_64>",  "Shape<_1,_1,_1>", "Cooperative"),
    "c128x128_2x1":  ("Shape<_128,_128,_64>",  "Shape<_2,_1,_1>", "Cooperative"),
    "c128x256_1x1":  ("Shape<_128,_256,_64>",  "Shape<_1,_1,_1>", "Cooperative"),
    "c128x256_2x1":  ("Shape<_128,_256,_64>",  "Shape<_2,_1,_1>", "Cooperative"),
    "c256x128_1x1":  ("Shape<_256,_128,_64>",  "Shape<_1,_1,_1>", "Cooperative"),
    "c256x128_2x1":  ("Shape<_256,_128,_64>",  "Shape<_2,_1,_1>", "Cooperative"),
    "p64x256_1x1":   ("Shape<_64,_256,_64>",   "Shape<_1,_1,_1>", "Pingpong"),
    "p64x256_2x1":   ("Shape<_64,_256,_64>",   "Shape<_2,_1,_1>", "Pingpong"),
    "p64x256_4x1":   ("Shape<_64,_256,_64>",   "Shape<_4,_1,_1>", "Pingpong"),
}
CONFIG_NAMES = tuple(DX_CONFIGS)

# The rule: by epilogue ("act": the L3 backward, dY [M, Cin] @ W3 [Cin, hidden] * slope(a2);
# "residual": the L1 backward, dY [M, hidden] @ W1 [hidden, Cin] + grad), the WIDTH CLASS of the wider operand
# (max(N, K) >= 2048: the 3x cells 3072 / 1536; else the 1x cells 1024 / 512) and the M band (geometric midpoints
# between the measured M values, as in gemm_forward).  H100 SXM seeds (us, x native; the
# WINNERS of the retired backend, N = 512 cells in the wide class):
#   act narrow:  32768 p64x256_2x1 (87); 65536 c128x128_1x1 (156); 131072 p64x256_2x1 (323); 262144 c128x256_2x1
#                (586); 524288 c128x256_2x1 (1257); 1048576 c256x128_2x1 (2389)
#   act wide:    32768 c128x128_2x1 (518); 131072 p64x256_2x1 (2054); 524288 c128x256_1x1 (8161)
#   res narrow:  32768 p64x256_1x1 (70); 65536 c128x128_1x1 (127); 131072 p64x256_4x1 (259); 262144 c128x128_1x1
#                (469); 524288 p64x256_4x1 (1000); 1048576 c128x128_1x1 (1939)
#   res wide:    32768 c256x128_1x1 (451); 131072 c256x128_1x1 (1881); 524288 c128x256_1x1 (7539)
_WIDE = 2048
_RULE = {
    ("act", False):      ((46341, "p64x256_2x1"), (92682, "c128x128_1x1"), (185364, "p64x256_2x1"),
                          (370728, "c128x256_2x1"), (741455, "c128x256_2x1"), (None, "c256x128_2x1")),
    ("act", True):       ((65536, "c128x128_2x1"), (262144, "p64x256_2x1"), (None, "c128x256_1x1")),
    ("residual", False): ((46341, "p64x256_1x1"), (92682, "c128x128_1x1"), (185364, "p64x256_4x1"),
                          (370728, "c128x128_1x1"), (741455, "p64x256_4x1"), (None, "c128x128_1x1")),
    ("residual", True):  ((262144, "c256x128_1x1"), (None, "c128x256_1x1")),
}
_EPILOGUES = ("residual", "act")


def tile_for(M: int, N: Optional[int] = None, K: Optional[int] = None, epilogue: Optional[str] = None) -> str:
    """The dx configuration of an M = N_batch * H * W (the architecture interface's form), refined by the dx geometry
    when given: N = Cin (the output width), K = Cout (the reduction width), epilogue "residual" / "act".  Missing
    parts default to the residual epilogue at the narrow width class.  Raises UnsupportedOperation for M < 1, an
    N / K that is not a multiple of 8, or an unknown epilogue -- no substitute."""
    M = int(M)
    if M < 1:
        raise UnsupportedOperation(f"gemm_backward_sm90: tile_for needs M >= 1, got {M}")
    for name, v in (("N", N), ("K", K)):
        if v is not None and (int(v) < 8 or int(v) % 8):
            raise UnsupportedOperation(f"gemm_backward_sm90: {name} = {v} must be a multiple of 8 (the TMA alignment)")
    epi = "residual" if epilogue is None else str(epilogue)
    if epi not in _EPILOGUES:
        raise UnsupportedOperation(f"gemm_backward_sm90: unknown dx epilogue {epilogue!r} (residual / act)")
    wide = (N is not None and K is not None) and max(int(N), int(K)) >= _WIDE
    for bound, cfg in _RULE[(epi, wide)]:
        if bound is None or M <= bound:
            return cfg
    raise AssertionError("unreachable")


_EXT = None


def _tu_source(name, tile, cluster, sched):
    return (f'#include "gemm_backward_kernel.cuh"\n'
            f"DX_SIG(dx_{name}) {{ return run_dx<{tile}, {cluster}, sm90_ffn_bwd::{sched}>"
            f"(dY, W, residual, act, raster, swizzle); }}\n")


def _binding_source(names):
    decl = ("torch::Tensor dx_{s}(torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, "
            "c10::optional<torch::Tensor>, c10::optional<int64_t>, c10::optional<int64_t>);")
    df = ('  m.def("dx_{s}", &dx_{s}, py::arg("dY"), py::arg("W"), py::arg("residual")=py::none(), '
          'py::arg("act")=py::none(), py::arg("raster")=py::none(), py::arg("swizzle")=py::none());')
    decls = "\n".join(decl.format(s=s) for s in names)
    defs = "\n".join(df.format(s=s) for s in names)
    return (f"#include <torch/extension.h>\nnamespace py = pybind11;\n{decls}\n"
            f"PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {{\n{defs}\n}}\n")


def _load_ext(build_dir=None, verbose=None, cutlass=None):
    """Lazy memoized extension: generated pybind binding + one generated TU per configuration (returns
    (module, configuration names))."""
    global _EXT
    if _EXT is not None:
        return _EXT
    header = _HERE / "gemm_backward_kernel.cuh"
    if not header.is_file():
        raise FileNotFoundError(f"Missing {header}")
    build_dir = (Path(build_dir).expanduser() if build_dir is not None
                 else kernel_cache_dir(EXT_NAME))
    names = list(DX_CONFIGS)
    gen = {build_dir / "bind_gemm_backward.cu": _binding_source(names)}
    for n in names:
        gen[build_dir / f"gemm_backward_{n}.cu"] = _tu_source(n, *DX_CONFIGS[n])
    mod = load_kernel_extension(
        EXT_NAME, list(gen.keys()), arch=ARCH,
        build_dir=build_dir,
        extra_cuda_cflags=["-DGEMM_BF16", "-DNDEBUG"],   # NDEBUG: device asserts are calls that serialize wgmma (ptxas C7510)
        extra_include_paths=[_HERE],
        gate_headers=[header],
        gen_sources=gen,
        cutlass_root=cutlass, verbose=verbose, tag="gemm_backward_sm90")
    used = {cfg for rule in _RULE.values() for _, cfg in rule}
    missing = sorted(used.symmetric_difference(names))
    if missing:
        raise RuntimeError(f"gemm_backward_sm90: compiled configurations differ from the reachable selection rule: {missing}")
    _EXT = (mod, names)
    return _EXT


def _check_nhwc(x: torch.Tensor, name: str) -> None:
    if not (torch.is_tensor(x) and x.is_cuda and x.dtype is torch.bfloat16 and x.ndim == 4 and x.is_contiguous()):
        raise UnsupportedOperation(f"gemm_backward_sm90: {name} must be CUDA bf16 contiguous NHWC, got "
                                   f"{'shape=' + str(tuple(x.shape)) + ' dtype=' + str(x.dtype) + ' stride=' + str(tuple(x.stride())) if torch.is_tensor(x) else type(x).__name__}")


def _check_w2d(w: torch.Tensor, name: str) -> None:
    if not (torch.is_tensor(w) and w.is_cuda and w.dtype is torch.bfloat16 and w.ndim == 2 and w.is_contiguous()):
        raise UnsupportedOperation(f"gemm_backward_sm90: {name} must be CUDA bf16 contiguous 2D [Cout,Cin], got "
                                   f"{'shape=' + str(tuple(w.shape)) + ' dtype=' + str(w.dtype) + ' stride=' + str(tuple(w.stride())) if torch.is_tensor(w) else type(w).__name__}")


class FFNBackward:
    def __init__(self, verbose: bool = False):
        self._binding, self.cfgs = _load_ext(verbose=verbose or None)

    def dx(self, dY: torch.Tensor, W: torch.Tensor,
           residual: Optional[torch.Tensor] = None,
           act: Optional[torch.Tensor] = None,
           raster: int = 0,
           swizzle: int = 1) -> torch.Tensor:
        """dY @ W [+ residual | * slope(act)] -- exactly one of residual / act.  The act slope is the COMPILE-TIME
        alpha 0.2 (DX_LEAKY_SLOPE).  raster / swizzle are the persistent scheduler's runtime knobs at the values
        the H100 measurement used (0, 1); they change nothing numerically."""
        _check_nhwc(dY, "dY")
        _check_w2d(W, "W")
        if residual is not None and act is not None:
            raise UnsupportedOperation("gemm_backward_sm90: dx takes residual OR act, not both")
        if residual is not None:
            _check_nhwc(residual, "residual")
            epi = "residual"
        elif act is not None:
            _check_nhwc(act, "act")
            epi = "act"
        else:
            raise UnsupportedOperation("gemm_backward_sm90: dx needs one epilogue operand (residual or act); the "
                                       "plain product is not a block route")
        M = int(dY.shape[0] * dY.shape[1] * dY.shape[2])
        K, N = int(W.shape[0]), int(W.shape[1])       # dY [M, K=Cout] @ W [K, N=Cin]
        fn = getattr(self._binding, f"dx_{tile_for(M, N, K, epi)}")
        return fn(dY, W, residual, act, int(raster), int(swizzle))

    def symbols(self) -> list[str]:
        return [x for x in dir(self._binding) if x.startswith("dx_")]
