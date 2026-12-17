# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm120 (RTX PRO 6000 Blackwell, cc 12.0) fused FFN forward GEMMs -- L1 / L1N / L3 -- with a DETERMINISTIC
configuration rule.

    from R3GAN2.kernels.sm120.gemm_forward import FFNForward, config_for
    ffn = FFNForward()                       # builds / imports gemm_ffn_sm120 (memoized)
    a1  = ffn.l1(x, w1, bias)                # lrelu(x @ w1^T + bias, 0.2)
    a1  = ffn.l1n(x, w1, bias, noise, scale) # lrelu(x @ w1^T + bias + noise[:, None] * scale[None, :], 0.2)
    out = ffn.l3(a2, w3, residual)           # a2 @ w3^T + residual

x NHWC bf16 4-D contiguous [N, H, W, K] (M = N * H * W rows), w bf16 2-D contiguous [Cout, K] (ColumnMajor B: as
stored), bias / scale fp32 contiguous [Cout], noise fp32 contiguous [M], residual bf16 NHWC of the output's shape;
output NHWC bf16 [N, H, W, Cout].  CUTLASS 2.x GemmUniversal + Sm80 EVT compiled for sm_120a (the only bf16
tensor-op path on cc 12.0; gemm_ffn_kernel.cu): fp32 accumulation, the epilogue in fp32 (bias / noise FMA, the
lrelu with the FIXED slope contract.FIXED_ALPHA = 0.2, the residual add), ONE bf16 rounding at the store.
The dW GEMMs are cuBLAS (ops/cublas_1x1, bf16 in / fp32 out).

Configuration selection (``config_for(variant, M, N, K) -> str``) is a complete deterministic RULE over the admissible
domain: the winner of the nearest MEASURED (op, M) cell, the bands being cut between the measured M values, extended
to the whole domain (below the smallest / above the largest measured M the nearest band applies).  There is no
runtime timing, no lookup table that can miss and no "first admissible configuration" fallback; ``api.preflight``
evaluates the rule for every declared block before step 1.

sm120 seed (the retired backend's WINNERS map, measured on the RTX
PRO 6000 Blackwell (the 600 W workstation edition tuned the map; the 300 W Max-Q re-validated it on 2026-09-07 --
"a 72-config sweep leaves the existing winners within 2 % at r16 / r32") at batch 1024 x res 8 / 16 / 32, i.e.
M = 65536 / 262144 / 1048576, N/K = 1024/512 (1x widths); the two 8-warp tiles tb128x256_s4_sw4 (SW4) and
tb256x128_s3_sw8 (SW8), whose margins against each other were ~1 %):
    L1  : SW8 at every measured M                          -> SW8 everywhere
    L1N : SW4 at 65536, SW8 at 262144 / 1048576           -> M <= 65536: SW4, above: SW8
    L3  : SW8 at 65536, SW4 at 262144 / 1048576           -> M <= 65536: SW8, above: SW4
    DXR : SW4 at every measured M                          -> SW4 everywhere        (gemm_backward.tile_for)
    DXS : SW4 at every measured M                          -> SW4 everywhere
The band boundary sits AT the r8 cell (65536) rather than at the log-midpoint (131072): the production batch-512
cells M = 131072 / 524288 (r16 / r32) then take the r16+ winners, which are what the retired backend ran there
(its per-op fallback) and what the Max-Q re-validation found within 2 %; M = 32768 (r8 at batch 512) takes the
nearest measured cell's winner (65536).  Other widths (N, K) use the same rule: the tiles do not depend on N / K
beyond the alignment rule (the 3x widths 1536 / 3072 are unmeasured on this hardware).

Admissible domain (the GEMM's own requirements, not a whitelist; ``config_for`` raises UnsupportedOperation naming
the violated rule):
    M >= 1                       CUTLASS predicates partial M tiles
    N % 8 == 0, K % 8 == 0       kAlign = 8 bf16 elements = 16 B: the cp.async mainloop and the EVT row / aux loads
                                 are 16-byte vectors (the binding also requires 16-byte-aligned storage at run time)
    M, N, K <= 2^31 - 1          the GEMM problem size is int32
    M * N <= 2^31 - 1,           the operands' element counts fit int32 (the EVT aux / output tensors and the
    M * K <= 2^31 - 1            block's own 32-bit activation indexing, contract.MAX_ACTIVATION_ELEMENTS)
    the selected tile's shared storage <= 99 KB: cc 12.0's per-block opt-in limit, a RESOURCE rule checked when the
                                 extension loads (SW4 = 96 KB, SW8 = 72 KB); a rule must never name a tile the
                                 device cannot hold
The extension's own can() (CUTLASS can_implement on the problem) is consulted BEFORE the output is allocated; a
disagreement with this rule raises -- no other tile is tried.
"""
from __future__ import annotations

import torch

from R3GAN2.kernels.contract import FIXED_ALPHA
from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm120 import ARCH, CC
from R3GAN2.kernels.sm120 import build as _build

__all__ = ["FFNForward", "config_for", "RULE", "TILES_USED", "VARIANT_OPS", "FORWARD_VARIANTS", "BACKWARD_VARIANTS",
           "SW4", "SW8", "rule_config", "check_domain", "tiles_of", "load_verified"]

_INT32_MAX = 2 ** 31 - 1
_SMEM_BLOCK_BYTES = 99 * 1024        # cc 12.0: the per-block opt-in shared-memory limit

# The forward variants and the backward epilogues, and the extension op each one runs (entry name = f"{op}_{tile}").
VARIANT_OPS = {"L1": "l1", "L1N": "l1n", "L3": "l3", "DXR": "dxr", "DXS": "dxs"}
FORWARD_VARIANTS = ("L1", "L1N", "L3")
BACKWARD_VARIANTS = ("DXR", "DXS")

# ------------------------------------------------------------------------------------------------- the sm120 rule
SW4 = "tb128x256_s4_sw4"       # 128x256x32 tile, 8 warps of 64x64, 4 stages, swizzle 4   (96 KB)
SW8 = "tb256x128_s3_sw8"       # 256x128x32 tile, 8 warps of 64x64, 3 stages, swizzle 8   (72 KB)
_R8_M = 65536                  # the r8 measured cell (batch 1024 x 8 x 8): the band boundary of the module docstring
# op -> bands ((M upper bound or None, tile), ...): the first band whose bound is None or >= M applies.
RULE = {
    "L1":  ((None, SW8),),
    "L1N": ((_R8_M, SW4), (None, SW8)),
    "L3":  ((_R8_M, SW8), (None, SW4)),
}


def tiles_of(rule: dict) -> tuple:
    """Every tile a band table can return (enumerable: the load-time resource check needs it)."""
    return tuple(sorted({tile for bands in rule.values() for _, tile in bands}))


TILES_USED = tiles_of(RULE)


def rule_config(rule: dict, variant: str, M: int) -> str:
    """The tile of ``variant`` at ``M`` rows by a band table (pure arithmetic)."""
    bands = rule.get(str(variant))
    if bands is None:
        raise UnsupportedOperation(f"{ARCH}.gemm_ffn: variant {variant!r} has no band in this rule ({sorted(rule)})")
    for bound, tile in bands:
        if bound is None or M <= bound:
            return tile
    raise AssertionError("unreachable: the last band of every op is unbounded")


def check_domain(what: str, M: int, N: int, K: int) -> tuple:
    """The admissible domain of the module docstring; raises UnsupportedOperation naming the violated rule."""
    M, N, K = int(M), int(N), int(K)
    if M < 1:
        raise UnsupportedOperation(f"{what}: M = {M} rows; M >= 1 required")
    if N < 8 or N % 8 or K < 8 or K % 8:
        raise UnsupportedOperation(f"{what}: (N, K) = {(N, K)}; N and K must be multiples of 8 (the 16-byte vector "
                                   f"alignment of the bf16 operands: cp.async mainloop and EVT loads)")
    if max(M, N, K) > _INT32_MAX:
        raise UnsupportedOperation(f"{what}: (M, N, K) = {(M, N, K)}; every extent must fit int32 (the GEMM problem size)")
    if M * N > _INT32_MAX or M * K > _INT32_MAX:
        raise UnsupportedOperation(f"{what}: (M, N, K) = {(M, N, K)}; M * N and M * K must be <= 2^31 - 1 (int32 element "
                                   f"indexing of the operands)")
    return M, N, K


def config_for(variant: str, M: int, N: int, K: int) -> str:
    """The DETERMINISTIC tile of one forward GEMM (variant L1 / L1N / L3, M rows, N = Cout, K = Cin) by the band
    rule of the module; raises UnsupportedOperation outside the admissible domain.  No substitute, no tuning."""
    v = str(variant)
    if v not in FORWARD_VARIANTS:
        raise UnsupportedOperation(f"{ARCH}.gemm_forward: unknown forward variant {variant!r} (L1 / L1N / L3)")
    M, N, K = check_domain(f"{ARCH}.gemm_forward.{v}", M, N, K)
    return rule_config(RULE, v, M)


config_for.rule = RULE

# ------------------------------------------------------------------------------------------------- the extension
_VERIFIED: dict = {}      # (major, minor) -> True once the rules were verified against the extension


def load_verified(forward_rule: dict, backward_rule: dict):
    """The FFN GEMM extension with the two band tables verified ONCE against it: every tile the rules can name must
    exist in the binary for every op it is named for, and its shared storage must fit cc 12.0's per-block limit
    (the resource rule).  Raises RuntimeError on a disagreement (a package defect, not a request outside the
    contract)."""
    ext = _build.gemm_extension()
    if not _VERIFIED.get(CC):
        names = list(ext.names())
        expected = {f"{VARIANT_OPS[v]}_{tile}" for rule in (forward_rule, backward_rule)
                    for v, bands in rule.items() for _, tile in bands}
        if set(names) != expected or len(names) != len(expected):
            raise RuntimeError(f"production GEMM exports {names} disagree with reachable set {sorted(expected)}")
        index = {n: i for i, n in enumerate(names)}
        for rule, variants in ((forward_rule, FORWARD_VARIANTS), (backward_rule, BACKWARD_VARIANTS)):
            for variant in variants:
                if variant not in rule:
                    raise RuntimeError(f"{ARCH}.gemm_ffn: the band table lacks {variant}")
                for _, tile in rule[variant]:
                    entry = f"{VARIANT_OPS[variant]}_{tile}"
                    if entry not in index:
                        raise RuntimeError(f"{ARCH}.gemm_ffn: the selection rule names {entry}, which the gemm_ffn_{ARCH} "
                                           f"extension does not define ({len(names)} entries)")
                    smem = int(ext.smem(index[entry]))
                    if smem > _SMEM_BLOCK_BYTES:
                        raise RuntimeError(f"{ARCH}.gemm_ffn: the selection rule names {entry} ({smem} B of shared "
                                           f"storage), which exceeds cc 12.0's per-block limit of {_SMEM_BLOCK_BYTES} B "
                                           f"(resource rule)")
        _VERIFIED[CC] = True
    return ext


def _load():
    """The production loader of this package's GEMM extension (prebuild.py: memoized, no arguments)."""
    from R3GAN2.kernels.sm120 import gemm_backward
    return load_verified(RULE, gemm_backward.RULE)


# ------------------------------------------------------------------------------------------------- operand checks
def check_activation(t, name: str, what: str) -> tuple:
    """A CUDA bf16 4-D contiguous NHWC activation; returns (M, C)."""
    if not (torch.is_tensor(t) and t.is_cuda):
        raise UnsupportedOperation(f"{what}: {name} must be a CUDA tensor, got {getattr(t, 'device', type(t).__name__)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"{what}: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous():
        raise UnsupportedOperation(f"{what}: {name} must be a 4-D contiguous NHWC tensor, got shape {tuple(t.shape)} "
                                   f"strides {tuple(t.stride())}")
    return int(t.shape[0] * t.shape[1] * t.shape[2]), int(t.shape[3])


def check_vector(t, like, name: str, what: str, dtype, numel: int) -> None:
    """A contiguous 1-D vector operand (bias / scale / noise) of ``dtype`` with ``numel`` elements on x's device."""
    if not (torch.is_tensor(t) and t.is_cuda and t.device == like.device):
        raise UnsupportedOperation(f"{what}: {name} must be a CUDA tensor on {like.device}, got "
                                   f"{getattr(t, 'device', type(t).__name__)}")
    if t.dtype is not dtype:
        raise UnsupportedOperation(f"{what}: {name} must be {dtype}, got {t.dtype} (nothing is cast)")
    if not t.is_contiguous() or t.numel() != numel:
        raise UnsupportedOperation(f"{what}: {name} must be a contiguous vector of {numel} elements, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")


def check_weight(w, x, what: str) -> tuple:
    """w: CUDA bf16 2-D contiguous on x's device; returns (rows, cols) (the caller relates them to x)."""
    if not (torch.is_tensor(w) and w.is_cuda and w.device == x.device):
        raise UnsupportedOperation(f"{what}: w must be a CUDA tensor on {x.device}, got {getattr(w, 'device', type(w).__name__)}")
    if w.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"{what}: w must be bf16 (rounded ONCE by the operand pack), got {w.dtype}")
    if w.dim() != 2 or not w.is_contiguous():
        raise UnsupportedOperation(f"{what}: w must be a 2-D contiguous tensor, got shape {tuple(w.shape)} strides {tuple(w.stride())}")
    return int(w.shape[0]), int(w.shape[1])


def run_entry(ext, index: dict, op: str, tile: str, what: str, x, w, M: int, N: int, K: int, **kw):
    """One GEMM launch through the extension: the entry the rule named, its can() consulted BEFORE the output is
    allocated (a disagreement raises; no other tile is tried), then the binding's own checks and the launch."""
    i = index[f"{op}_{tile}"]
    if not ext.can(i, M, N, K):
        raise UnsupportedOperation(f"{what}: the extension's {op}_{tile}.can() rejects (M, N, K) = {(M, N, K)} "
                                   f"(CUTLASS can_implement disagrees with the domain rule; no other tile is tried)")
    D = torch.empty(M, N, device=x.device, dtype=torch.bfloat16)
    ext.run(i, x.view(M, K), w, D, **kw)
    return D.view(int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), N)


class FFNForward:
    """The forward 1x1 GEMMs: l1 / l1n / l3.  Every call validates its ORIGINAL operands
    (device capability, dtype, layout, shapes, the domain rule) BEFORE the output is allocated; the binding
    re-checks natively (16-byte alignment, the epilogue's required operands) and raises; a kernel failure
    propagates.  No autograd: the block's Functions own the backward."""

    def __init__(self):
        from R3GAN2.kernels.sm120 import gemm_backward
        self.rule = RULE
        self.ext = load_verified(RULE, gemm_backward.RULE)
        self._index = {n: i for i, n in enumerate(self.ext.names())}

    @property
    def cfgs(self) -> tuple:
        """Every tile name of the extension's forward entries (the measurement tool's candidate set)."""
        return tuple(sorted({n.split("_", 1)[1] for n in self._index if n.startswith("l1_")}))

    def _run(self, variant: str, x, w, M: int, N: int, K: int, **kw):
        what = f"{ARCH}.gemm_forward.{variant}"
        _build.check_device(x.device, what)
        M, N, K = check_domain(what, M, N, K)
        return run_entry(self.ext, self._index, VARIANT_OPS[variant], rule_config(self.rule, variant, M), what,
                         x, w, M, N, K, **kw)

    def _weight(self, w, x, K: int, what: str) -> int:
        N, Kw = check_weight(w, x, what)
        if Kw != K:
            raise UnsupportedOperation(f"{what}: w is [{N}, {Kw}] but x has {K} channels (w must be [Cout, Cin])")
        return N

    def l1(self, x, w, bias):
        """a1 = lrelu(x @ w^T + bias, 0.2): x NHWC bf16, w bf16 [Cout, Cin], bias fp32 [Cout]."""
        what = f"{ARCH}.gemm_forward.L1"
        M, K = check_activation(x, "x", what)
        N = self._weight(w, x, K, what)
        check_vector(bias, x, "bias", what, torch.float32, N)
        return self._run("L1", x, w, M, N, K, bias=bias, alpha=float(FIXED_ALPHA))

    def l1n(self, x, w, bias, noise, scale):
        """a1 = lrelu(x @ w^T + bias + noise[:, None] * scale[None, :], 0.2): noise fp32 [M], scale fp32 [Cout]."""
        what = f"{ARCH}.gemm_forward.L1N"
        M, K = check_activation(x, "x", what)
        N = self._weight(w, x, K, what)
        check_vector(bias, x, "bias", what, torch.float32, N)
        check_vector(noise, x, "noise", what, torch.float32, M)
        check_vector(scale, x, "scale", what, torch.float32, N)
        return self._run("L1N", x, w, M, N, K, bias=bias, noise=noise, scale=scale, alpha=float(FIXED_ALPHA))

    def l3(self, x, w, residual):
        """out = x @ w^T + residual: residual bf16 NHWC contiguous of the output's shape [N, H, W, Cout]."""
        what = f"{ARCH}.gemm_forward.L3"
        M, K = check_activation(x, "x", what)
        N = self._weight(w, x, K, what)
        Mr, Cr = check_activation(residual, "residual", what)
        if residual.device != x.device:
            raise UnsupportedOperation(f"{what}: residual on {residual.device}, x on {x.device}")
        if tuple(residual.shape[:3]) != tuple(x.shape[:3]) or Cr != N:
            raise UnsupportedOperation(f"{what}: residual must be [N, H, W, Cout] = {tuple(x.shape[:3]) + (N,)}, got "
                                       f"{tuple(residual.shape)}")
        return self._run("L3", x, w, M, N, K, aux=residual.view(Mr, Cr))
