# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""R3GAN2/kernels/sm90/grouped_conv.py -- the grouped 3x3 convolution surface of the fused block on Hopper (L2).

WGMMA halo kernel (grouped_conv_kernel.cu): group width 32, stride 1, pad 1, NHWC bf16, fp32 accumulation, fp32
epilogue, ONE bf16 rounding at the store.  One binary serves the forward and the transposed convolution
(host-side weight transform + pack).  Three fused epilogues: lrelu (the activation route), the activation-slope
multiply (the dgrad-slope and conv-slope routes) and the slope multiply with the db / ds channel reductions fused
in (``gconv32_dgrad_slope_stats``: this architecture's designated db / ds path, ``DGRAD_STATS = True``).

Admissibility is a GENERAL rule on the dimensions (there is no list of resolutions, no fallback, no
alternate algorithm, no autotuning):

    in_scope(N, C, H, W)  <=>  C % 128 == 0 (the slabs of 1 / 2 / 4 groups all divide 4 groups), N >= 1, and
                                   (H == 8 and W == 8 and N % 2 == 0)     the image-PAIR path (IS8)
                                or (H % 16 == 0 and W % 8 == 0)           the 16-row tile grid (generic)
                               within the kernel TU's resource limits: every extent <= 2^31 - 1 (int arguments /
                               TMA coordinates) and H * W * C * 2 < 2^40 (the TMA tensor map's image stride, B).
                               The epilogue addresses pixels with int64: there is no 16 * W * C bound here.

Configuration selection is a DETERMINISTIC rule over that domain (``_config_act`` / ``_config_slope`` /
``_config_stats``), seeded by the H100 SXM measurement of 2026-09 (the WINNERS map of the retired backend,
N = 512 = the production per-call batch, C = 1024 / 3072, 8x8 / 16x16 / 32x32; the N = 1024 cells are listed
where they disagreed):

    act (gconv32_act)            8x8: gw_g1w4_s2 (C 1024: 74 us) | gw_g1w4_s3 (C 3072: 226 us)  -> C < 2048 ? s2 : s3
                                 16x16 C 1024: gw_tw16_g1w4_s2 (269 us; N 1024 measured gw_g4w16_s2)
                                 16x16 C 3072: gw_g4w16_s2 (789 us); 32x32 C 1024: gw_g4w16_s2 (1075 us, N 1024 too)
                                 32x32 C 3072: gw_g2w8_s2 (3162 us)
                                 rule: H*W <= 256 and C < 2048 and W % 16 == 0 -> gw_tw16_g1w4_s2;
                                       H*W >= 1024 and C >= 2048 -> gw_g2w8_s2; otherwise gw_g4w16_s2
    slope (dgrad_slope / conv_slope)   8x8: gw_g2w8_s2 (103 / 302 us, both widths, N 1024 too)
                                 16x16: gw_g4w16_s2 (325 / 963 us; N 1024 C 1024 measured gw_tw16_g2w8_s2)
                                 32x32 C 1024: gw_tw16_g2w8_s2 (1322 us; N 1024 measured gw_g4w16_s2)
                                 32x32 C 3072: gw_g4w16_s2 (4031 us)
                                 rule: H*W >= 1024 and C < 2048 and W % 16 == 0 -> gw_tw16_g2w8_s2; otherwise gw_g4w16_s2
    slope_stats (dgrad_slope_stats)    8x8: gw_g1w4_s3 (C 1024: 109 us) | gw_g2w8_s2 (C 3072: 298 us; N 1024 C 1024 too)
                                 16x16 / 32x32, both widths: gw_tw16_g2w8_s2 (349 / 1115 / 1375 / 4554 us)
                                 rule: 8x8 -> C < 2048 ? gw_g1w4_s3 : gw_g2w8_s2; W % 16 == 0 -> gw_tw16_g2w8_s2;
                                       otherwise gw_g1w4_s3 (the register-uncapped 4-warp configuration: the stats
                                       epilogue needs register headroom; unmeasured W % 16 != 0 geometry)
    Unmeasured regions (48x48, 64x64, 16x32, 32x8, ...) take the same rule; every configuration runs the same
    per-tile arithmetic over more or fewer tiles (each tile's result is what that tile produces at the measured
    cells), unmeasured speed.  The rule never declines a geometry in_scope admits: the TW = 16 configurations are
    named only when W % 16 == 0, the 8x8 path only names TW = 8 configurations, and every configuration fits
    Hopper's 227 KB opt-in shared memory (the extension's can() is consulted and a disagreement RAISES; no other
    configuration is tried).

The extension instantiates those six configurations (gw_g1w4_s2, gw_g1w4_s3, gw_g2w8_s2, gw_g4w16_s2,
gw_tw16_g1w4_s2, gw_tw16_g2w8_s2) x {lrelu, slope, slope+db, slope+db+ds} x {pair, generic} and the two wgrad
configurations of grouped_wgrad.py, and nothing else (no plain fprop, no autograd Function, no cuDNN / fp32 /
torch route, no sign bitmap, no mma.sync configurations).  The application's block Functions run these ops
inside their own forward / backward bodies; nothing here records an autograd graph.

Real limits that remain, and what extending each one needs (a new kernel variant certified on hardware, never a
parameter or a list entry):
    * H % 16 != 0 and not 8x8 (4x4, 8x16, 12x12): the generic tile is 16 rows of ONE image and the IS8 path
      interleaves exactly two 8x8 images (a 6-D TMA box and a new epilogue lane map for anything else).
    * W % 8 != 0: the tile is 8 (or 16) columns wide; a partial last column tile needs a masked epilogue store
      (the halo TMA box already zero-fills out-of-bounds columns; the store does not mask).
    * N odd at 8x8: the pair path's TMA box carries two images; an odd tail needs a half-pair epilogue path.
    * C % 128 != 0: the smallest slab is one group (C % 32 would do for gw_g1w4_*), but the block contract and
      the wgrad reduce geometry are written for 4-group slabs; a 1- / 2- / 3-group tail slab of the 4-group
      configurations needs a masked weight box and MMA count.
    * the resource limits above are genuine int32 / descriptor bounds of the kernel TU.
    The whole block (forward AND backward) also needs grouped_wgrad's rule (the same geometry here: the wgrad
    kernel shares the halo loader), so a square stage resolution R trains at R == 8 or R % 16 == 0.

Public surface (nothing else is public):
    ext()                                          the extension handle (builds on first use; one extension holds
                                                   the conv AND the wgrad kernels: grouped_wgrad.build_extension
                                                   returns the same handle)
    warm(device=None)                              build now for ``device`` (must be cc 9.0)
    in_scope(N, C, H, W) -> bool                   the general rule above (pure arithmetic; no extension load)
    gconv32_act(x, w, alpha, key)                  -> a2  = lrelu(conv(x, w), alpha)          bf16 channels_last
    gconv32_dgrad_slope(dz2, w, a1, alpha, key)    -> dz1 = convT(dz2, w) * slope(a1)         bf16 channels_last
    gconv32_conv_slope(x, w, src, alpha, key)      -> q   = conv(x, w) * slope(src)           bf16 channels_last
    gconv32_dgrad_slope_stats(dz2, w, a1, alpha, noise, want_db, want_ds, key) -> (dz1, db, ds)
    invalidate_caches(key=None)

Admissibility (every op, BEFORE any launch; errors.UnsupportedOperation, a RuntimeError, names the operand and
the violated rule): x / dz2 must be a CUDA bf16 4-D channels_last tensor whose shape passes in_scope on a cc 9.0
device; w must be bf16 [C, 32, 3, 3] on x's device (the caller rounds the effective weight to bf16 ONCE: no cast
here); alpha must be a finite number in [0, 1]; the slope source (a1 / src) must be bf16 channels_last of x's
shape on x's device; noise (stats) fp32 contiguous [N*H*W] on x's device.  The binding repeats the geometry and
layout checks natively and adds the 16-byte TMA alignment rule; a failed check there raises before the output is
allocated.  Nothing is cast, copied, padded or re-laid-out on the way to the kernel.

Slope convention: slope = alpha where the bf16 source's SIGN BIT is set (so -0 -> alpha:
the faithful slope of a negative pre-activation that underflowed through alpha * y), else 1.

Stats contract (the reduction contract of ops/dbds_reduce): db[c] = sum over pixels of the STORED
bf16 dz1, ds[c] = sum noise[pix] * dz1 with fmaf leaves, fp32 accumulation, a fixed (peer, warp) partial order +
a finalizer -- deterministic (the grid is a pure function of shape, device and binary), bitwise on replay.  The
association differs from the SWEEP tree of ops/dbds_reduce (both fp32 sums of the same bf16 leaves).

Caches: the weight packs keyed on a tensor (+ version) or on a key object (+ its parameter
signature; ``key`` may be ``(key object, config)``) also record tensor.cache_stamp(key) and miss when the global
epoch or the key's epoch moved (tensor.invalidate); invalidate_caches() here bumps those epochs and drops the
entries.  Every cached tensor carries a tensor.StreamReady record so a hit from another stream orders after the
producing stream and pins the storage.
"""
from __future__ import annotations

import os
import weakref

import torch
from torch.utils.weak import WeakTensorKeyDictionary as _WeakTensorKeyDictionary

from R3GAN2.kernels.build.runtime import cached_device_cc as _cached_device_cc
from R3GAN2.kernels.common import load_kernel_extension as _load_kernel_extension
from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.tensor import (
    StreamReady as _StreamReady, tensor_version as _tensor_version, module_slots as _module_slot_table,
    cache_stamp as _stamp, invalidate as _invalidate_epoch,
)

_HERE = os.path.dirname(os.path.abspath(__file__))

__all__ = ["ext", "warm", "in_scope", "CONFIGS", "WGRAD_CONFIGS", "gconv32_act", "gconv32_dgrad_slope",
           "gconv32_conv_slope", "gconv32_dgrad_slope_stats", "invalidate_caches"]

_CC = (9, 0)
_INT32_MAX = 2 ** 31 - 1
_TMA_STRIDE_LIMIT = 2 ** 40          # bytes: cuTensorMapEncodeTiled's bound on every global stride
_TILE_ROWS = 16                      # the generic tile grid: 16 rows (TH of grouped_conv_kernel.cu)
_TILE_COLS = 8                       # ... of 8 columns (TW = 8; the TW = 16 configurations need W % 16)
_WIDE_C = 2048                       # the width class boundary of the rules (C 1024 vs 3072 measured)

# The configuration table of grouped_conv_kernel.cu, in index order (verified at load): GS groups per slab, the
# TMA ring depth, the tile width TW, the register-budget hint OCC.
CONFIGS = ("gw_g1w4_s2", "gw_g1w4_s3", "gw_g2w8_s2", "gw_g4w16_s2", "gw_tw16_g1w4_s2", "gw_tw16_g2w8_s2")
_TILE_WIDTH = {"gw_g1w4_s2": 8, "gw_g1w4_s3": 8, "gw_g2w8_s2": 8, "gw_g4w16_s2": 8,
               "gw_tw16_g1w4_s2": 16, "gw_tw16_g2w8_s2": 16}
WGRAD_CONFIGS = ("wgw_s2", "wgw_s3_o3")     # grouped_wgrad.CONFIGS: the same extension holds them

_EXT = None


def ext():
    """Lazy memoized extension handle -- importing this module never compiles; the first kernel USE does.  One
    rank builds, the rest hold (build/coordination build_gate); binaries live in the external content-addressed
    cache.  The extension is an sm_90a build: it runs on cc 9.0 only, and every device
    check of this module refuses anything else, so one handle per process is one handle per capability."""
    global _EXT
    if _EXT is None:
        mod = _load_kernel_extension(
            "grouped_conv_sm90",
            # two-TU split: the kernel TU has ZERO torch headers (torch/extension.h in a kernel TU made ptxas spill)
            [os.path.join(_HERE, "grouped_conv_kernel.cu"),
             os.path.join(_HERE, "grouped_conv_binding.cpp")],
            arch="90a",
            extra_cuda_cflags=["-DNDEBUG"],   # device asserts are calls that serialize the wgmma pipeline (C7510)
            tag="gconv32_sm90")
        names = tuple(mod.names())
        if names != CONFIGS:
            raise RuntimeError(f"grouped_conv_sm90: the extension's configuration table {names} is not the production "
                               f"table {CONFIGS}")
        wnames = tuple(mod.wgrad_names())
        if wnames != WGRAD_CONFIGS:
            raise RuntimeError(f"grouped_conv_sm90: the extension's wgrad table {wnames} is not the production table "
                               f"{WGRAD_CONFIGS}")
        _EXT = mod
    return _EXT


def warm(device=None) -> None:
    """Build (or load from the cache) the extension so the first production call compiles nothing.  ``device``
    None = the current CUDA device when one exists (a GPU-less prebuild only loads the binary).  A device that is
    not cc 9.0 raises."""
    ext()
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise UnsupportedOperation(f"gconv32_sm90: warm needs a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _check_cc(device)


# ------------------------------------------------------------------------------------------------ admissibility
def _scope_violation(N: int, C: int, H: int, W: int):
    """None when [N, C, H, W] is admissible, else the violated rule (the general rule of the module docstring;
    pure arithmetic, no extension load)."""
    if N < 1 or C < 1 or H < 1 or W < 1:
        return "every extent must be >= 1 (a TMA tensor map needs nonzero extents)"
    if max(N, C, H, W) > _INT32_MAX:
        return "every extent must fit int32 (kernel arguments / TMA coordinates)"
    if C % 128:
        return "C % 128 == 0 required (group slabs of 32 channels, 4 groups per 128)"
    if H == 8 and W == 8:
        if N % 2:
            return "N must be even at 8x8 (the image-pair path consumes two images per tile)"
    elif H % _TILE_ROWS or W % _TILE_COLS:
        return ("H == W == 8 (the image-pair path) or H % 16 == 0 and W % 8 == 0 (the 16-row tile grid) "
                "required; no kernel serves this geometry")
    if H * W * C * 2 >= _TMA_STRIDE_LIMIT:
        return "H * W * C * 2 < 2^40 required (the TMA tensor map's image-stride limit, bytes)"
    return None


def in_scope(N: int, C: int, H: int, W: int) -> bool:
    """The general admissibility rule of the grouped conv (module docstring): C % 128 == 0, N >= 1, and either
    8x8 with N even (the image-pair path) or H % 16 == 0 and W % 8 == 0 (the 16-row tile grid), within the int32
    / TMA resource limits.  Pure arithmetic: no extension is loaded and no device is consulted."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    return _scope_violation(N, C, H, W) is None


def _require_scope(N: int, C: int, H: int, W: int) -> None:
    why = _scope_violation(N, C, H, W)
    if why is not None:
        raise UnsupportedOperation(f"gconv32_sm90: [N={N}, C={C}, {H}x{W}] is outside the kernels' geometry: {why}")


# ------------------------------------------------------------------------------------------------ the rules
def _config_act(N: int, C: int, H: int, W: int) -> str:
    """The lrelu-epilogue configuration of a geometry (the act rule of the module docstring).  Raises outside
    in_scope."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    _require_scope(N, C, H, W)
    if H == 8 and W == 8:
        return "gw_g1w4_s3" if C >= _WIDE_C else "gw_g1w4_s2"
    pixels = H * W
    if pixels <= 256 and C < _WIDE_C and W % 16 == 0:
        return "gw_tw16_g1w4_s2"
    if pixels >= 1024 and C >= _WIDE_C:
        return "gw_g2w8_s2"
    return "gw_g4w16_s2"


def _config_slope(N: int, C: int, H: int, W: int) -> str:
    """The slope-epilogue configuration of a geometry (dgrad_slope and conv_slope; the slope rule of the module
    docstring).  Raises outside in_scope."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    _require_scope(N, C, H, W)
    if H == 8 and W == 8:
        return "gw_g2w8_s2"
    if H * W >= 1024 and C < _WIDE_C and W % 16 == 0:
        return "gw_tw16_g2w8_s2"
    return "gw_g4w16_s2"


def _config_stats(N: int, C: int, H: int, W: int) -> str:
    """The slope + db / ds configuration of a geometry (the slope_stats rule of the module docstring).  Raises
    outside in_scope."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    _require_scope(N, C, H, W)
    if H == 8 and W == 8:
        return "gw_g2w8_s2" if C >= _WIDE_C else "gw_g1w4_s3"
    if W % 16 == 0:
        return "gw_tw16_g2w8_s2"
    return "gw_g1w4_s3"


def _index(name: str, N: int, C: int, H: int, W: int) -> int:
    """The extension index of a configuration the rule named, after the extension's own can() (tile width and
    the shared-memory budget of the active device) agreed; a disagreement raises -- no other configuration is
    tried."""
    i = CONFIGS.index(name)
    if W % _TILE_WIDTH[name]:          # the rule's own invariant (a TW = 16 name only with W % 16 == 0)
        raise AssertionError(f"gconv32_sm90: the rule named {name} (tile width {_TILE_WIDTH[name]}) for W = {W}")
    if not ext().can(i, N, C, H, W):
        raise UnsupportedOperation(f"gconv32_sm90: configuration {name} is rejected by the extension's can() for "
                                   f"[N={N}, C={C}, {H}x{W}] (tile width / shared-memory budget of the device); no "
                                   f"other configuration is tried")
    return i


# ------------------------------------------------------------------------------------------------ operand checks
def _check_cc(device) -> None:
    if _cached_device_cc(device) != _CC:
        raise UnsupportedOperation(f"gconv32_sm90: device {device} is cc {_cached_device_cc(device)}; this package "
                                   f"serves cc {_CC} (sm_90a) only")


def _check_activation(t, name: str) -> tuple:
    """x / dz2: CUDA bf16 4-D channels_last on a cc 9.0 device, shape in scope.  Returns (N, C, H, W)."""
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be a CUDA tensor, got {type(t).__name__}"
                                   f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")
    N, C, H, W = (int(v) for v in t.shape)
    _require_scope(N, C, H, W)
    _check_cc(t.device)
    return N, C, H, W


def _check_weight(w, x, C: int, name: str = "w") -> None:
    """w: bf16 [C, 32, 3, 3] on x's device (any strides: the pack is one gather in logical order)."""
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.device != x.device:
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be a CUDA tensor on {x.device}, got "
                                   f"{type(w).__name__}{'' if not isinstance(w, torch.Tensor) else ' on ' + str(w.device)}")
    if w.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be bf16 (rounded ONCE by the caller), got {w.dtype}")
    if tuple(w.shape) != (C, 32, 3, 3):
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be [C, 32, 3, 3] = [{C}, 32, 3, 3], got {tuple(w.shape)}")


def _check_slope_source(src, x, name: str) -> None:
    """a1 / src: bf16 channels_last, x's shape, x's device."""
    if not isinstance(src, torch.Tensor) or not src.is_cuda or src.device != x.device:
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be a CUDA tensor on {x.device}, got "
                                   f"{type(src).__name__}{'' if not isinstance(src, torch.Tensor) else ' on ' + str(src.device)}")
    if src.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be bf16, got {src.dtype}")
    if tuple(src.shape) != tuple(x.shape) or not src.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"gconv32_sm90: {name} must be channels_last of the operand's shape {tuple(x.shape)}, "
                                   f"got shape {tuple(src.shape)} strides {tuple(src.stride())}")


def _check_noise(noise, x, N: int, H: int, W: int) -> None:
    """noise (stats): fp32 contiguous 1-D [N*H*W] on x's device (NHWC pixel order: the L1 forward's noise column)."""
    if not isinstance(noise, torch.Tensor) or not noise.is_cuda or noise.device != x.device:
        raise UnsupportedOperation(f"gconv32_sm90: noise must be a CUDA tensor on {x.device}, got "
                                   f"{type(noise).__name__}{'' if not isinstance(noise, torch.Tensor) else ' on ' + str(noise.device)}")
    if noise.dtype is not torch.float32:
        raise UnsupportedOperation(f"gconv32_sm90: noise must be fp32 (never quantized), got {noise.dtype}")
    if noise.dim() != 1 or not noise.is_contiguous() or noise.numel() != N * H * W:
        raise UnsupportedOperation(f"gconv32_sm90: noise must be a contiguous fp32 vector of N*H*W = {N * H * W} "
                                   f"entries, got shape {tuple(noise.shape)} strides {tuple(noise.stride())}")


def _check_alpha(alpha) -> float:
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise UnsupportedOperation(f"gconv32_sm90: alpha must be a number in [0, 1], got {alpha!r}") from None
    if not (0.0 <= a <= 1.0):          # a NaN fails both comparisons
        raise UnsupportedOperation(f"gconv32_sm90: alpha must be in [0, 1], got {a}")
    return a


# ------------------------------------------------------------------------------------------------ weight packs
_DIRECT_IDX: dict = {}       # (C, dgrad, device) -> (int64 [C, 288] source-index map, StreamReady)


def _direct_idx(C: int, dgrad: bool, device) -> torch.Tensor:
    """Direct gather map raw [C, 32, 3, 3] -> packed [C, 288] (k = ci + 32*kx + 96*ky;
    the dgrad map applies the per-group co<->ci transpose + rot180 first), derived by running the transform chain
    on an arange tensor: exact by construction, built once per (C, dgrad, device).  Every pack is then ONE
    torch.take (a single gather kernel) instead of a permute / reshape / flip chain."""
    key = (C, dgrad, device)
    hit = _DIRECT_IDX.get(key)
    if hit is None:
        src = torch.arange(C * 288, dtype=torch.int64, device=device).view(C, 32, 3, 3)
        if dgrad:
            src = (src.view(C // 32, 32, 32, 3, 3).transpose(1, 2)
                      .flip(3, 4).reshape(C, 32, 3, 3))
        idx = src.permute(0, 2, 3, 1).reshape(C, 288).contiguous()
        hit = _DIRECT_IDX[key] = (idx, _StreamReady(device))
    hit[1].use(hit[0])                   # built on another stream: order after it and pin the storage
    return hit[0]


_pack_cache = _WeakTensorKeyDictionary()     # weak keys: id()-reuse of collected tensors aliased a plain id-dict
_dgrad_cache = _WeakTensorKeyDictionary()


def _pack(w: torch.Tensor) -> torch.Tensor:
    # [C,32,3,3] -> [C,288] (k = c + 32*dx + 96*dy): the kernel TU's weight order
    ver = _tensor_version(w)                     # None: an inference tensor, never cached
    hit = _pack_cache.get(w) if ver is not None else None
    if hit is not None and hit[0] == ver and hit[3] == _stamp(w):      # version AND invalidation epoch
        hit[2].use(hit[1])
        return hit[1]
    C = w.size(0)
    packed = torch.take(w, _direct_idx(C, False, w.device))
    if ver is not None:
        _pack_cache[w] = (ver, packed, _StreamReady(w.device), _stamp(w))
    return packed


def _pack_dgrad(w: torch.Tensor) -> torch.Tensor:
    """Pack for the transposed conv: convT(., w) == conv(., w').

    Per group g: w'[a, b, ky, kx] = w[b, a, 2-ky, 2-kx] (co<->ci transpose + spatial flip).  Same kernel binary,
    different pack.  Cached on (w, version)."""
    ver = _tensor_version(w)
    hit = _dgrad_cache.get(w) if ver is not None else None
    if hit is not None and hit[0] == ver and hit[3] == _stamp(w):      # version AND invalidation epoch
        hit[2].use(hit[1])
        return hit[1]
    C = w.size(0)
    packed = torch.take(w, _direct_idx(C, True, w.device))
    if ver is not None:
        _dgrad_cache[w] = (ver, packed, _StreamReady(w.device), _stamp(w))
    return packed


_MODULE_PACKS = weakref.WeakKeyDictionary()   # key object -> [sig, fwd_pack, dgrad_pack]; entries die with the key
_MODULE_SLOTS = weakref.WeakKeyDictionary()   # module -> ((owner._parameters / ._buffers dict, name), ...): the SLOTS


def _module_slots(m) -> tuple:
    """The parameter / buffer slots of a module tree, cached per module (tensor.module_slots: ONE implementation
    shared with the frozen-operand key).  _module_sig reads the CURRENT tensor out of each slot, so a REPLACED
    Parameter is seen as a new object with its own data_ptr / version, and a REPLACED SUBMODULE at any depth
    rebuilds the table.  Only parameters / buffers added to or removed from an existing module need
    invalidate_caches(m)."""
    return _module_slot_table(m, _MODULE_SLOTS)[3]


def _module_sig(m) -> tuple:
    # Cheap change-detector: in-place updates (optimizer step, NormalizeWeight, copy_) bump _version; .data
    # reassignment changes data_ptr; a replaced Parameter changes both (it is read fresh from its slot).
    # None when any tensor is an inference tensor (no version counter): the caller must not cache on it.
    if not isinstance(m, torch.nn.Module):
        ts = list(m.parameters()) + list(m.buffers())
    else:
        ts = [p for p in (d.get(n) for d, n in _module_slots(m)) if p is not None]
    sig = []
    for p in ts:
        v = _tensor_version(p)
        if v is None:
            return None
        sig.append((v, p.data_ptr()))
    return tuple(sig)


def invalidate_caches(key=None) -> None:
    """Invalidate the weight-pack caches of one key object (or of everything when None): bumps the invalidation
    epoch of the key (tensor.invalidate -- the global epoch for None), which every pack entry compares on a hit,
    and drops the entries this key holds.  Needed after a write that bypasses the version counter (``.data`` in
    place) or a STRUCTURAL change to a keyed module (parameters / buffers added or removed); parameter /
    submodule replacement and ordinary in-place updates are detected by the signature itself.  No extension is
    loaded here."""
    _invalidate_epoch(key)
    if isinstance(key, tuple):
        key = key[0]
    if key is None:
        _MODULE_PACKS.clear()
        _MODULE_SLOTS.clear()
        _pack_cache.clear()
        _dgrad_cache.clear()
        return
    _MODULE_PACKS.pop(key, None)
    _MODULE_SLOTS.pop(key, None)
    ts = (list(key.parameters()) if hasattr(key, "parameters") else []) + (list(key.buffers()) if hasattr(key, "buffers") else [])
    for p in ts:                                                            # tensor-keyed packs of its parameters AND buffers
        _pack_cache.pop(p, None)
        _dgrad_cache.pop(p, None)


def _pack_keyed(w: torch.Tensor, key, dgrad: bool) -> torch.Tensor:
    """Pack with an optional stable cache key.  A derived (normalized, gain-folded) weight is a FRESH tensor every
    call, so the identity-keyed cache misses every production call; keying on the owning key object + parameter
    version signature makes repeated calls within a step hit and invalidates exactly on weight updates.

    ``key``: the owning module / key object (anything with parameters() and buffers(): the block's
    operands.L2Key), or ``(key, config)`` where config is every plain value the derived weight depends on besides
    the key's tensors (gain, centering, ...), or None (tensor-keyed cache only).
    CONTRACT: same key tensor versions (+ w shape / dtype + config) => same derived weight."""
    module, cfg = key if isinstance(key, tuple) else (key, None)
    if module is None:
        return _pack_dgrad(w) if dgrad else _pack(w)
    msig = _module_sig(module)
    if msig is None or w.is_inference():          # inference tensors: no version counters to key on
        return _pack_dgrad(w) if dgrad else _pack(w)
    sig = msig + (tuple(w.shape), w.dtype, cfg, _stamp(module))     # + the invalidation epoch of the key
    ent = _MODULE_PACKS.get(module)
    if ent is None or ent[0] != sig:
        ent = [sig, None, None]
        _MODULE_PACKS[module] = ent
    i = 2 if dgrad else 1
    if ent[i] is None:
        ent[i] = ((_pack_dgrad(w) if dgrad else _pack(w)), _StreamReady(w.device))
    ent[i][1].use(ent[i][0])            # a hit from another stream waits for the pack and pins its storage
    return ent[i][0]


# ------------------------------------------------------------------------------------------------ the ops
def gconv32_act(x: torch.Tensor, w: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """a2 = lrelu(conv3x3(x, w), alpha): the block's L2 stage with the activation gain already folded into w.

    x bf16 channels_last [N, C, H, W] (in_scope), w bf16 [C, 32, 3, 3] (the effective L2 weight rounded once),
    alpha in [0, 1], key = the pack-cache key (see _pack_keyed) or None.  Returns bf16 channels_last, one
    rounding after the fp32 lrelu.  Raises UnsupportedOperation before any launch on any inadmissible operand.
    No autograd: the caller's Function owns the backward (gconv32_dgrad_slope[_stats] + grouped_wgrad)."""
    N, C, H, W = _check_activation(x, "x")
    _check_weight(w, x, C)
    a = _check_alpha(alpha)
    i = _index(_config_act(N, C, H, W), N, C, H, W)
    return ext().run_act(i, x, _pack_keyed(w, key, False), a)


def gconv32_dgrad_slope(dz2: torch.Tensor, w: torch.Tensor, a1: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """dz1 = convT(dz2, w) * slope(a1), one kernel (the L2 backward of the block, without the reductions).

    dz2 = the gradient wrt the L2 pre-activation (bf16 channels_last, in_scope), w = the RAW-ORDER effective L2
    weight bf16 [C, 32, 3, 3] (the dgrad transform + pack happen here, cached), a1 = the block's post-activation-1
    tensor (bf16 channels_last, dz2's shape).  slope from a1's SIGN BIT: alpha at -0 (a1 == -0 only arises when
    y1 < 0 underflowed through alpha * y1, so alpha is the faithful slope), 1 at +0 (torch's leaky_relu_backward
    uses > 0 and gives alpha at +0, so a torch reference must mask exact-zero sites).
    Raises UnsupportedOperation before any launch on any inadmissible operand."""
    N, C, H, W = _check_activation(dz2, "dz2")
    _check_weight(w, dz2, C)
    _check_slope_source(a1, dz2, "a1")
    a = _check_alpha(alpha)
    i = _index(_config_slope(N, C, H, W), N, C, H, W)
    return ext().run_slope(i, dz2, _pack_keyed(w, key, True), a, a1)


def gconv32_conv_slope(x: torch.Tensor, w: torch.Tensor, src: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """q = conv3x3(x, w) * slope(src), one kernel: the slope epilogue with the FORWARD pack (the explicit VJP's q
    step, q = conv(p, w2) * slope(y2)).  slope = 1 where src's sign bit is clear, else alpha (src == -0 -> alpha).
    Operands as gconv32_dgrad_slope (src takes a1's role).  Raises UnsupportedOperation before any launch on any
    inadmissible operand."""
    N, C, H, W = _check_activation(x, "x")
    _check_weight(w, x, C)
    _check_slope_source(src, x, "src")
    a = _check_alpha(alpha)
    i = _index(_config_slope(N, C, H, W), N, C, H, W)
    return ext().run_slope(i, x, _pack_keyed(w, key, False), a, src)


def gconv32_dgrad_slope_stats(dz2: torch.Tensor, w: torch.Tensor, a1: torch.Tensor, alpha: float = 0.2, noise=None,
                              want_db: bool = False, want_ds: bool = False, key=None):
    """(dz1, db, ds) = (convT(dz2, w) * slope(a1), sum_pix dz1, sum_pix noise * dz1): the L2 backward WITH the
    db / ds channel reductions of the L1 backward fused into the same kernel's epilogue (this architecture's
    designated db / ds path: sm90.DGRAD_STATS).  The reductions ride the STORED bf16 dz1 (fp32
    accumulation, fmaf leaves for ds, the noise never quantized, a fixed-order reduce: deterministic), so dz1 is
    not re-read from HBM.

    dz2 / w / a1 / alpha / key as gconv32_dgrad_slope; noise = the L1 forward's fp32 noise column [N*H*W] (NHWC
    pixel order), required when want_ds; want_db / want_ds select the returned reductions (db when either is
    wanted -- the kernel always accumulates it -- and ds only with noise).  Returns (dz1 bf16 channels_last, db
    fp32 [C] | None, ds fp32 [C] | None).  Without any wanted reduction this is gconv32_dgrad_slope.  Raises
    UnsupportedOperation before any launch on any inadmissible operand (want_ds without noise included); there is
    no torch route for the reductions."""
    want_db, want_ds = bool(want_db), bool(want_ds)
    if not (want_db or want_ds):
        return gconv32_dgrad_slope(dz2, w, a1, alpha, key), None, None
    N, C, H, W = _check_activation(dz2, "dz2")
    _check_weight(w, dz2, C)
    _check_slope_source(a1, dz2, "a1")
    a = _check_alpha(alpha)
    if want_ds:
        if noise is None:
            raise UnsupportedOperation("gconv32_sm90: dgrad_slope_stats with want_ds needs the fp32 noise column")
        _check_noise(noise, dz2, N, H, W)
    else:
        noise = None                        # db only: the ds partials are not accumulated
    i = _index(_config_stats(N, C, H, W), N, C, H, W)
    dz1, db, ds = ext().run_slope_stats(i, dz2, _pack_keyed(w, key, True), a, a1, noise)
    return dz1, (db if want_db else None), (ds if want_ds else None)
