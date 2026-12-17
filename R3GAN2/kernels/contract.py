# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Kernel capability rules, the immutable model-derived operation descriptors, the shared block types and the
validation of every public call.

There is NO fixed-shape whitelist here.  Support is defined by the general constraints the kernels actually impose
(divisibility, layout, alignment, resource limits) on the dimensions a model constructor requested; a dimension that
satisfies them works without a source edit, one that violates them raises ``UnsupportedOperation`` naming the rule.
The package installer (``R3GAN2/kernels/install.py``, inside the package) derives the descriptors from the
constructed models; the batteries build them directly.  This module imports no extension and no model.

Three responsibilities are kept apart: the model constructor defines the requested architecture (the descriptor
fields), the kernels impose their requirements (``*_capability``), and ``api.preflight`` prepares the concrete
operations for a device (``Readiness``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import torch

from .packed_state import SignState
from typing import Union

from R3GAN2.kernels.errors import UnsupportedOperation

# The compile-time leaky slope of the dx GEMM epilogue and the L1 activation (DX_LEAKY_SLOPE); a block with another
# slope has no implementation (a rebuild with another slope would be a new package).
FIXED_ALPHA = 0.2

# The architecture table: compute capability -> the kernel package that implements the block on it (an EXACT
# (major, minor); a sibling capability of the same major is NOT inferred: sm_100a / sm_90a / sm_120a binaries run on
# that one capability, the sm8x binaries are built per capability).  Every package exposes the same operation
# interface (``load(device) -> ArchOps``).  This is the whole dispatch: no registry, no probing.
ARCHS = {
    (8, 0): "sm80",      # GA100 (A100 / A30): the sm89 sources built for sm_80 -- BUILT BLIND, never run on hardware
    (8, 6): "sm86",      # GA102 (RTX A6000 / A40 / 3090): the sm89 sources built for sm_86, sm86-measured selection
    (8, 9): "sm89",      # Ada (L40S / L40 / RTX 6000 Ada)
    (9, 0): "sm90",      # Hopper (H100 / H200), sm_90a
    (10, 0): "sm100",    # Blackwell B200, sm_100a
    (12, 0): "sm120",    # RTX PRO 6000 Blackwell, sm_120a
}
HARDWARE_UNVERIFIED = ("sm80",)     # builds only: no hardware certification exists (reported, never claimed passing)


def arch_of(cc) -> str:
    """The kernel package of a compute capability; UnsupportedOperation for a capability outside ARCHS."""
    key = (int(cc[0]), int(cc[1]))
    arch = ARCHS.get(key)
    if arch is None:
        known = ", ".join(f"{a}.{b} ({n})" for (a, b), n in sorted(ARCHS.items()))
        raise UnsupportedOperation(f"no kernel implementation for compute capability {key[0]}.{key[1]}: the package "
                                   f"serves exactly {known}; a sibling capability of the same major is not inferred")
    return arch


@dataclass(frozen=True)
class ArchOps:
    """What one architecture package's ``load(device)`` returns: the loaded handles of the
    four fused-block operations on that device.  ``dgrad_stats``: the grouped conv's dgrad-slope kernel also
    delivers the db / ds channel reductions (``gconv.gconv32_dgrad_slope_stats``); declared by the package, never
    probed."""
    arch: str
    gemm_fwd: Any               # .l1(x, w, b) / .l1n(x, w, b, noise, scale) / .l3(x, w, residual)   NHWC bf16
    gemm_bwd: Any               # .dx(dY, W, residual=None, act=None)                                 NHWC bf16
    gconv: Any                  # module: gconv32_act / gconv32_dgrad_slope / gconv32_conv_slope / in_scope / invalidate_caches
    wgrad: Any                  # module: gconv_wgrad(a1, dz2) / wgrad_config(N, C, H, W)
    config_for: Any             # gemm_forward.config_for(variant, M, N, K) -> str  (raises outside the domain)
    tile_for: Any               # gemm_backward.tile_for(M) -> str                  (raises outside the domain)
    dgrad_stats: bool = False

BOUNDARIES = ("normal", "fp32_in", "fp32_out")
_BOUNDARY_NORMAL, _BOUNDARY_FP32_IN, _BOUNDARY_FP32_OUT = 0, 1, 2
_BOUNDARY_MODES = {"normal": _BOUNDARY_NORMAL, "fp32_in": _BOUNDARY_FP32_IN, "fp32_out": _BOUNDARY_FP32_OUT}


def boundary_mode(name: str) -> int:
    try:
        return _BOUNDARY_MODES[name]
    except KeyError:
        raise UnsupportedOperation(f"unknown precision boundary {name!r} (normal / fp32_in / fp32_out)") from None


# ================================================================================================= precision policy
# The process settings the designated implementations assume (training_loop.py establishes them once): IEEE fp32
# for every fp32 GEMM / convolution (the head GEMMs, the boundary GEMMs' fp32 outputs), no reduced-precision
# reductions.  ``check_precision`` runs at preflight and at every public computation entry (attribute reads only)
# so an incompatible later change is detected BEFORE the affected computation; the package never toggles a flag.
_REQUIRED_FLAGS = (
    ("torch.backends.cuda.matmul.allow_tf32", lambda: torch.backends.cuda.matmul.allow_tf32, False),
    ("torch.backends.cudnn.allow_tf32", lambda: torch.backends.cudnn.allow_tf32, False),
    ("torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction",
     lambda: torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, False),
    ("torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction",
     lambda: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction, False),
)
_REQUIRED_PRECISION_STRINGS = (
    ("torch.backends.cuda.matmul.fp32_precision", lambda: getattr(torch.backends.cuda.matmul, "fp32_precision", "ieee")),
    ("torch.backends.cudnn.conv.fp32_precision", lambda: getattr(getattr(torch.backends.cudnn, "conv", None), "fp32_precision", "ieee")),
)


def check_precision() -> None:
    """Raise UnsupportedOperation when the process's precision settings are not the ones the kernels assume."""
    for name, get, want in _REQUIRED_FLAGS:
        if bool(get()) != want:
            raise UnsupportedOperation(f"precision policy: {name} must be {want} for the kernel package (the "
                                       f"installer establishes IEEE fp32 transactionally); it is {get()!r}")
    for name, get in _REQUIRED_PRECISION_STRINGS:
        v = get()
        if str(v) not in ("ieee",):
            raise UnsupportedOperation(f"precision policy: {name} must be 'ieee', it is {v!r}")


def precision_snapshot() -> tuple:
    return tuple((n, bool(g())) for n, g, _ in _REQUIRED_FLAGS) + tuple((n, str(g())) for n, g in _REQUIRED_PRECISION_STRINGS)


# ================================================================================================= descriptors
@dataclass(frozen=True)
class FFNSpec:
    """One feed-forward block of a model at one per-call batch: the constructor's dimensions plus the block's role
    (noise injection, precision boundary).  ``groups`` is what the constructor built (hidden / channels-per-group);
    the kernels require 32 channels per group (below)."""
    batch: Optional[int]
    cin: int
    hidden: int
    groups: int
    res: int
    noise: bool
    boundary: str
    alpha: float = FIXED_ALPHA
    act_gain: float = 1.0
    centered: Tuple[bool, bool, bool] = (True, True, True)

    def __post_init__(self):
        if self.boundary not in BOUNDARIES:
            raise UnsupportedOperation(f"FFNSpec.boundary must be one of {BOUNDARIES}, got {self.boundary!r}")
        if len(self.centered) != 3:
            raise UnsupportedOperation("FFNSpec.centered: one flag per layer (L1, L2, L3)")

    @property
    def x_dtype(self) -> torch.dtype:
        return torch.float32 if self.boundary == "fp32_in" else torch.bfloat16

    @property
    def out_dtype(self) -> torch.dtype:
        return torch.float32 if self.boundary == "fp32_out" else torch.bfloat16

    @property
    def k1(self) -> int:
        return self.cin + (2 if self.noise else 1)

    @property
    def rows(self) -> int:
        return self.batch * self.res * self.res

    def describe(self) -> Dict[str, Any]:
        return dict(vars(self))


# The kernels' rules on a block (the reasons are the implementation facts; see the module docstrings named):
#   hidden % 128 == 0      the grouped 3x3 kernels process 4 groups of 32 channels per slab (sm100/grouped_conv)
#   groups * 32 == hidden  32 channels per group is the grouped kernels' specialization (another grouping needs
#                          another kernel, not a silent change)
#   cin % 8 == 0           the 1x1 GEMM operands need Cin / Cout multiples of the TMA alignment (sm100/gemm_*)
#   res == 8 (batch even)  the 8x8 image-pair kernel; or res % 16 == 0: the generic 16-row-tile grouped kernel
#   or res % 16 == 0       (W % 8) and the 16x16-tile wgrad (W % 16); 4x4 stages need a new kernel variant
#   alpha == FIXED_ALPHA   compile-time slope of the dx GEMM epilogue and the L1 activation
#   elements < 2^31        one activation of the block ([batch, hidden, res, res]) is indexed with int32 in the
#                          bindings / GEMM index space
MAX_ACTIVATION_ELEMENTS = 2 ** 31 - 1


def ffn_capability(spec: FFNSpec) -> None:
    """Raise UnsupportedOperation with the violated rule when the kernels cannot serve ``spec``; return otherwise."""
    for name in (("batch",) if spec.batch is not None else ()) + ("cin", "hidden", "groups", "res"):
        if not isinstance(getattr(spec, name), int):
            raise UnsupportedOperation(f"ffn: {name} must be an integer, got {getattr(spec, name)!r}")
    if spec.batch is not None and spec.batch < 1:
        raise UnsupportedOperation(f"ffn: batch must be >= 1, got {spec.batch}")
    if spec.cin < 8 or spec.cin % 8:
        raise UnsupportedOperation(f"ffn: input width {spec.cin} must be a multiple of 8 (the 1x1 GEMMs' TMA alignment)")
    if spec.hidden < 128 or spec.hidden % 128:
        raise UnsupportedOperation(f"ffn: hidden width {spec.hidden} must be a multiple of 128 (the grouped 3x3 kernels "
                                   f"process 4 groups of 32 channels per slab)")
    if spec.groups < 1 or spec.groups * 32 != spec.hidden:
        raise UnsupportedOperation(f"ffn: the grouped 3x3 kernels implement 32 channels per group; hidden {spec.hidden} "
                                   f"with {spec.groups} groups violates groups * 32 == hidden")
    if not ((spec.res == 8 and (spec.batch is None or spec.batch % 2 == 0)) or (spec.res >= 16 and spec.res % 16 == 0)):
        raise UnsupportedOperation(f"ffn: resolution {spec.res} (batch {spec.batch}) is outside the grouped-conv / wgrad "
                                   f"kernels' geometry: 8x8 with an even batch, or a multiple of 16")
    if not isinstance(spec.alpha, (int, float)) or not isinstance(spec.act_gain, (int, float)):
        raise UnsupportedOperation("ffn: alpha and act_gain must be plain finite numbers")
    if not (math.isfinite(spec.alpha) and abs(spec.alpha - FIXED_ALPHA) <= 1e-6):
        raise UnsupportedOperation(f"ffn: the dx GEMM / L1 activation bind the leaky slope {FIXED_ALPHA} at build time; "
                                   f"the block's alpha is {spec.alpha}")
    if not (math.isfinite(spec.act_gain) and spec.act_gain > 0):
        raise UnsupportedOperation(f"ffn: act_gain must be a positive finite float, got {spec.act_gain}")
    if spec.batch is not None and spec.rows * spec.hidden > MAX_ACTIVATION_ELEMENTS:
        raise UnsupportedOperation(f"ffn: an activation of [{spec.batch}, {spec.hidden}, {spec.res}, {spec.res}] has "
                                   f"{spec.rows * spec.hidden} elements > 2^31 - 1 (int32 element indexing)")
    for name, count in (("input/output activation", spec.rows * spec.cin if spec.batch is not None else spec.res * spec.res * spec.cin),
                        ("W1", spec.hidden * spec.k1), ("W2", spec.hidden * 288),
                        ("W3", spec.cin * spec.hidden), ("pack statistics", 3 * (2 * spec.hidden + spec.cin))):
        if count > MAX_ACTIVATION_ELEMENTS:
            raise UnsupportedOperation(f"ffn: {name} has {count} elements > 2^31 - 1 (native int32 indexing)")


@dataclass(frozen=True)
class ResampleSpec:
    """One resampler call: ``res`` is the INPUT resolution; ``ratio`` the channel ratio (1: the interpolative 2x
    up / down; 2 / 4: the polyphase channel-changing transitions); ``channels`` the INPUT channel count."""
    batch: Optional[int]
    channels: int
    res: int
    ratio: int
    up: bool
    dtype: torch.dtype
    gain: bool
    vjp: bool

    def describe(self) -> Dict[str, Any]:
        d = dict(vars(self)); d["dtype"] = str(self.dtype); return d


def resample_capability(spec: ResampleSpec) -> None:
    if any(not isinstance(v, int) for v in ((spec.batch,) if spec.batch is not None else ()) + (spec.channels, spec.res, spec.ratio)) or spec.channels < 1:
        raise UnsupportedOperation("resample: batch, channels, resolution and ratio must be integers; channels must be positive")
    if spec.ratio not in (1, 2, 4):
        raise UnsupportedOperation(f"resample: channel ratio {spec.ratio} (1 = interpolative, 2 / 4 = polyphase) is the only geometry")
    if spec.dtype not in (torch.bfloat16, torch.float32):
        raise UnsupportedOperation(f"resample: bf16 or fp32 activations only, got {spec.dtype}")
    if spec.batch is not None and (spec.batch < 1 or spec.batch > 65535):
        raise UnsupportedOperation(f"resample: batch {spec.batch} outside 1..65535 (the kernels' grid)")
    if spec.res < 1 or (not spec.up and spec.res % 2):
        raise UnsupportedOperation(f"resample: input resolution {spec.res} (downsampling needs an even size)")
    if spec.ratio == 1:
        mult = 64 if spec.dtype is torch.bfloat16 else 32
        if spec.channels % mult:
            raise UnsupportedOperation(f"resample: {spec.channels} channels must be a multiple of {mult} for the ratio-1 "
                                       f"{'bf16' if mult == 64 else 'fp32'} kernel")
    else:
        narrow = spec.channels // spec.ratio if spec.up else spec.channels
        mult = 8 if spec.dtype is torch.bfloat16 else 4
        if narrow < mult or narrow % mult or (spec.up and spec.channels % spec.ratio):
            raise UnsupportedOperation(f"resample: the polyphase ratio-{spec.ratio} kernel needs the narrow side ({narrow} "
                                       f"channels) to be a multiple of {mult}")
        if not spec.gain:
            raise UnsupportedOperation("resample: the polyphase transitions require the per-channel fp32 gain")


@dataclass(frozen=True)
class HeadConvSpec:
    """One head convolution: ``kind`` "pointwise" (a 1x1 on an NCHW fp32 island) or "fullfield" (a grouped
    convolution whose kernel covers the whole input); ``x_shape`` the forward input (or the cotangent for a
    transpose)."""
    kind: str
    transpose: bool
    x_shape: Tuple[int, int, int, int]
    w_shape: Tuple[int, int, int, int]
    groups: int
    bias: bool

    def describe(self) -> Dict[str, Any]:
        return dict(vars(self))


def headconv_capability(spec: HeadConvSpec) -> None:
    from R3GAN2.kernels.ops.pointwise_gemm import fullfield_admissible, pointwise_admissible
    if spec.x_shape[0] is None:
        # Partial installation descriptor: all non-batch dimensions are known.
        # These GEMMs have no batch divisibility rule; do not fabricate a batch.
        _, c, h, w = spec.x_shape
        co, ci, kh, kw = spec.w_shape
        g = spec.groups
        ok = min(c, h, w, co, ci, kh, kw, g) > 0 and co % g == 0 and c % g == 0
        if spec.kind == "pointwise":
            ok = ok and g == 1 and (kh, kw) == (1, 1) and c == (co if spec.transpose else ci)
        elif spec.kind == "fullfield":
            ok = ok and not spec.bias and ((c == co and (h, w) == (1, 1)) if spec.transpose
                                           else (c == ci * g and (h, w) == (kh, kw)))
        else:
            ok = False
        if not ok:
            raise UnsupportedOperation(f"head convolution {spec.describe()} has no GEMM route")
        return
    if spec.kind == "pointwise":
        ok = pointwise_admissible(spec.x_shape, spec.w_shape, spec.groups, 0, spec.bias, transpose=spec.transpose)
    elif spec.kind == "fullfield":
        ok = fullfield_admissible(spec.x_shape, spec.w_shape, spec.groups, 0, False, transpose=spec.transpose) and not spec.bias
    else:
        raise UnsupportedOperation(f"head convolution kind {spec.kind!r} (pointwise / fullfield)")
    if not ok:
        raise UnsupportedOperation(f"head convolution {spec.describe()} has no GEMM route (ops/pointwise_gemm rules)")


# ================================================================================================= block types
@dataclass(frozen=True)
class FFNParams:
    """The raw parameters and explicit metadata of one feed-forward block (the application owns the tensors)."""
    W1: torch.Tensor            # [H, Cin + 1 (+1 when noise), 1, 1] fp32 (bias = last input column, noise scale = second-to-last)
    W2: torch.Tensor            # [H, 32, 3, 3] fp32
    W3: torch.Tensor            # [Cin, H, 1, 1] fp32
    centered: Tuple[bool, bool, bool]
    groups: int
    alpha: float
    act_gain: float
    noise: bool
    boundary: str = "normal"

    def __post_init__(self):
        if self.boundary not in BOUNDARIES:
            raise UnsupportedOperation(f"FFNParams.boundary must be normal / fp32_in / fp32_out, got {self.boundary!r}")
        if len(self.centered) != 3:
            raise UnsupportedOperation("FFNParams.centered: one flag per layer (L1, L2, L3)")
        if torch.is_tensor(self.act_gain) or torch.is_tensor(self.alpha):
            raise UnsupportedOperation("FFNParams.alpha / act_gain are plain floats")

    def __eq__(self, other):
        if not isinstance(other, FFNParams):
            return NotImplemented
        return (self.W1 is other.W1 and self.W2 is other.W2 and self.W3 is other.W3
                and tuple(self.centered) == tuple(other.centered) and int(self.groups) == int(other.groups)
                and float(self.alpha) == float(other.alpha) and float(self.act_gain) == float(other.act_gain)
                and bool(self.noise) == bool(other.noise) and self.boundary == other.boundary)

    def __hash__(self):
        return hash((id(self.W1), id(self.W2), id(self.W3), tuple(self.centered), int(self.groups), float(self.alpha),
                     float(self.act_gain), bool(self.noise), self.boundary))

    def spec(self, batch: int, res: int) -> FFNSpec:
        """The descriptor of this block at a per-call batch and a stage resolution (shapes read from the tensors)."""
        if any(not torch.is_tensor(t) or t.dim() != 4 for t in (self.W1, self.W2, self.W3)):
            raise UnsupportedOperation("ffn: raw weights must be 4-D tensors before descriptor inference")
        return FFNSpec(batch=None if batch is None else int(batch), cin=int(self.W3.shape[0]), hidden=int(self.W1.shape[0]), groups=int(self.groups),
                       res=int(res), noise=bool(self.noise), boundary=self.boundary, alpha=float(self.alpha),
                       act_gain=float(self.act_gain), centered=tuple(bool(c) for c in self.centered))


@dataclass
class FFNCache:
    """Explicit-VJP state: packed signs on SM100, BF16 post-activations elsewhere,
    plus the gains, descriptor and readiness used by forward."""
    params: FFNParams
    spec: FFNSpec
    y1: Union[torch.Tensor, SignState]
    y2: Union[torch.Tensor, SignState]
    input_gain: torch.Tensor
    residual_gain: torch.Tensor
    ready: Any
    x: Optional[torch.Tensor] = None
    vjp_recompute: bool = False
    _validate_original: Any = field(default=None, repr=False)
    # init fields deliberately survive dataclasses.replace: replacing a cached tensor cannot renew its snapshot.
    _versions: tuple = field(default=(), repr=False)
    _forward_state: tuple = field(default=(), repr=False)
    _mask_state: tuple = field(default=(), repr=False)


@dataclass(frozen=True)
class Readiness:
    """The loaded operation handles of ONE device (api.preflight builds it; every computation entry requires it).
    Immutable: a pending backward / VJP keeps the object its forward used.  ``training`` False = the evaluator's
    shared-op readiness (effective weights, resamplers, head GEMMs), which serves no fused-block entry."""
    device: torch.device
    cc: Tuple[int, int]
    training: bool
    arch: str = ""              # contract.ARCHS[cc]: the kernel package serving this device
    gemm_fwd: Any = None        # <arch>.gemm_forward.FFNForward (l1 / l1n / l3)
    gemm_bwd: Any = None        # <arch>.gemm_backward.FFNBackward (dx)
    gconv: Any = None           # <arch>.grouped_conv module
    wgrad: Any = None           # <arch>.grouped_wgrad module
    config_for: Any = None      # <arch>.gemm_forward.config_for
    tile_for: Any = None        # <arch>.gemm_backward.tile_for
    dgrad_stats: bool = False   # the arch's dgrad-slope kernel fuses db / ds (ArchOps.dgrad_stats)
    blockops: Any = None        # ops.blockops module
    normweight: Any = None      # ops.normweight module
    dbds: Any = None            # ops.dbds_reduce module
    resample: Any = None        # ops.resample.api module
    precision: tuple = ()
    specs: tuple = ()           # the descriptors checked at preflight (informational)

    def require_training(self, what: str) -> None:
        if not self.training:
            raise UnsupportedOperation(f"{what}: device {self.device} holds the evaluation readiness only (no fused-block "
                                       f"kernels); the training entries need api.preflight(device, specs, training=True)")


# ================================================================================================= call validation
def _dev(t) -> str:
    return str(getattr(t, "device", type(t).__name__))


def require_alignment(t: torch.Tensor, name: str, alignment: int) -> None:
    if t.data_ptr() % alignment:
        raise UnsupportedOperation(f"{name}: storage must be {alignment}-byte aligned, including the storage offset")


def validate_ffn_weights(params: FFNParams, *, device=None):
    """Static original-weight contract, also used before installation prepares handles."""
    if not isinstance(params, FFNParams):
        raise UnsupportedOperation("ffn: params must be a contract.FFNParams")
    weights = (("W1", params.W1), ("W2", params.W2), ("W3", params.W3))
    for name, t in weights:
        if not (torch.is_tensor(t) and t.is_cuda and t.dtype is torch.float32 and t.dim() == 4):
            raise UnsupportedOperation(f"ffn: {name} must be a 4-D fp32 CUDA tensor")
        if device is None:
            device = t.device
        if t.device != device:
            raise UnsupportedOperation(f"ffn: {name} must live on device {device}, got {t.device}")
        if not t.is_contiguous():
            raise UnsupportedOperation(f"ffn: original raw weight {name} must be contiguous, got strides {tuple(t.stride())}")
        require_alignment(t, f"ffn.{name}", 4)
        if not 1 <= t.numel() <= MAX_ACTIVATION_ELEMENTS:
            raise UnsupportedOperation(f"ffn: {name} element count must fit positive int32, got {t.numel()}")
    cin, hidden = params.W3.shape[0], params.W1.shape[0]
    for name, t, shape in (("W1", params.W1, (hidden, cin + (2 if params.noise else 1), 1, 1)),
                           ("W2", params.W2, (hidden, 32, 3, 3)), ("W3", params.W3, (cin, hidden, 1, 1))):
        if tuple(t.shape) != shape:
            raise UnsupportedOperation(f"ffn: {name} must have shape {shape}, got {tuple(t.shape)}")
    if 3 * (2 * hidden + cin) > MAX_ACTIVATION_ELEMENTS:
        raise UnsupportedOperation("ffn: pack statistics must fit int32 element indexing")
    return cin, device


def validate_ffn_parameters(params: FFNParams, input_gain, residual_gain, *, device=None) -> None:
    """Validate original raw weights and contiguous channel gains or a scalar."""
    cin, device = validate_ffn_weights(params, device=device)
    for name, t in (("input_gain", input_gain), ("residual_gain", residual_gain)):
        if not (torch.is_tensor(t) and t.is_cuda and t.device == device and t.dtype is torch.float32):
            raise UnsupportedOperation(f"ffn: {name} must be fp32 on device {device}, got {_dev(t)}")
        if not t.is_contiguous() or t.numel() not in (1, cin):
            raise UnsupportedOperation(f"ffn: {name} must be contiguous with {cin} channel values or one scalar, "
                                       f"got shape {tuple(t.shape)} strides {tuple(t.stride())}")
        require_alignment(t, f"ffn.{name}", 4)


def validate_ffn_call(x: torch.Tensor, params: FFNParams, input_gain: torch.Tensor, residual_gain: torch.Tensor,
                      spec: FFNSpec, *, cotangent: bool = False) -> None:
    """Every FFN entry's check of its ORIGINAL operands against the block's descriptor, before any preparation:
    device, dtype, layout, shapes, gains.  ``cotangent``: ``x`` is the explicit VJP's cotangent (the boundary's
    output dtype).  Raises UnsupportedOperation naming the operand, its property and the requirement."""
    what = "ffn_explicit_vjp" if cotangent else "ffn"
    if not (torch.is_tensor(x) and x.is_cuda):
        raise UnsupportedOperation(f"{what}: x must be a CUDA tensor, got {_dev(x)}")
    if x.dim() != 4:
        raise UnsupportedOperation(f"{what}: x must be 4-D [N, C, H, W], got {tuple(x.shape)}")
    if not x.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"{what}: x must be channels_last contiguous, got strides {tuple(x.stride())}")
    if not isinstance(spec, FFNSpec):
        raise UnsupportedOperation(f"{what}: spec must be a contract.FFNSpec descriptor")
    want = spec.out_dtype if cotangent else spec.x_dtype
    if x.dtype is not want:
        raise UnsupportedOperation(f"{what}: boundary {spec.boundary!r} takes a {want} {'cotangent' if cotangent else 'x'}, got {x.dtype}")
    # bf16 caller operands reach the vectorized/TMA GEMMs in place. An fp32 boundary is explicitly converted
    # to a new bf16 branch operand; its original fp32 residual is read by scalar-capable ATen operations.
    require_alignment(x, f"{what}.x", 16 if want is torch.bfloat16 else 4)
    if x.numel() > MAX_ACTIVATION_ELEMENTS:
        raise UnsupportedOperation(f"{what}: x exceeds int32 element indexing")
    n, c, h, w = (int(v) for v in x.shape)
    if (n, c, h, w) != (spec.batch, spec.cin, spec.res, spec.res):
        raise UnsupportedOperation(f"{what}: x is [{n}, {c}, {h}, {w}]; the block's descriptor is [{spec.batch}, {spec.cin}, "
                                   f"{spec.res}, {spec.res}] (batch policy {spec.batch} per call, width {spec.cin}, "
                                   f"resolution {spec.res})")
    validate_ffn_parameters(params, input_gain, residual_gain, device=x.device)
    W1, W2, W3 = params.W1, params.W2, params.W3
    for name, t in (("W1", W1), ("W2", W2), ("W3", W3), ("input_gain", input_gain), ("residual_gain", residual_gain)):
        if not (torch.is_tensor(t) and t.is_cuda and t.device == x.device):
            raise UnsupportedOperation(f"{what}: {name} must live on x's device {x.device}, got {_dev(t)}")
        if t.dtype is not torch.float32:
            raise UnsupportedOperation(f"{what}: {name} must be fp32, got {t.dtype}")
    if tuple(W1.shape) != (spec.hidden, spec.k1, 1, 1):
        raise UnsupportedOperation(f"{what}: W1 must be [{spec.hidden}, {spec.k1}, 1, 1] (hidden, Cin + bias{' + noise' if spec.noise else ''}), got {tuple(W1.shape)}")
    if tuple(W2.shape) != (spec.hidden, 32, 3, 3):
        raise UnsupportedOperation(f"{what}: W2 must be [{spec.hidden}, 32, 3, 3], got {tuple(W2.shape)}")
    if tuple(W3.shape) != (spec.cin, spec.hidden, 1, 1):
        raise UnsupportedOperation(f"{what}: W3 must be [{spec.cin}, {spec.hidden}, 1, 1], got {tuple(W3.shape)}")
    if int(params.groups) != spec.groups or bool(params.noise) != spec.noise or params.boundary != spec.boundary \
            or float(params.alpha) != spec.alpha or float(params.act_gain) != spec.act_gain \
            or tuple(bool(c) for c in params.centered) != tuple(spec.centered):
        raise UnsupportedOperation(f"{what}: the parameters' metadata (groups {params.groups}, noise {params.noise}, "
                                   f"boundary {params.boundary}, alpha {params.alpha}, act_gain {params.act_gain}, centered "
                                   f"{tuple(params.centered)}) disagree with the descriptor {spec.describe()}")
