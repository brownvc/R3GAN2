# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""R3GAN2/kernels/sm100/grouped_conv.py -- the grouped 3x3 convolution surface of the fused block on B200 (L2).

Warp-specialized TMA/TMEM kernels (grouped_conv_kernel.cu: the image-pair and 16x8-tile kernels;
grouped_conv_ws_kernel.cu: the dense weight-stationary WS64 kernel, 2026-09-30): group width 32, stride 1, pad 1,
NHWC bf16, fp32 accumulation, fp32 epilogue, ONE bf16 rounding at the store.  One extension serves the forward and
the transposed convolution (host-side weight transform + pack).  Two fused epilogues: lrelu (the activation route)
and the activation-slope multiply (the dgrad-slope and conv-slope routes).  The three kernels are bitwise-identical
to each other on every geometry two of them share.

Admissibility is a GENERAL rule on the dimensions (there is no list of resolutions, no fallback, no
alternate algorithm, no autotuning):

    in_scope(N, C, H, W)  <=>  C % 128 == 0 (group slabs of 4 x 32 channels), N >= 1, and
                                   (H == 8 and W == 8 and N % 2 == 0)     the image-PAIR kernel (IS8)
                                or (H % 16 == 0 and W % 8 == 0)           the 16x8-tile kernel (generic)
                               within the kernel TU's resource limits: every extent <= 2^31 - 1 (int arguments /
                               TMA coordinates), 16 * W * C <= 2^31 - 1 (the epilogue addresses one 16-row tile
                               with int32 offsets), H * W * C * 2 < 2^40 (the TMA tensor map's image stride, B)

The geometry alone selects the kernel (the binding applies the same rule natively, so the pack chosen here always
matches the kernel launched there):

    geometry                          activation route             slope routes (dgrad_slope / conv_slope)
    8x8, N even                       IS8  FACT EPI2Q              IS8  FSLP UISSUE PARISSUE        (slab 4)
    H % 16 == 0 and W % 16 == 0       WS64 (weight-stationary)     WS64 (source panel in place)     (group pair)
    H % 16 == 0 and W % 8 == 0, else       FACT EPI2Q UISSUE            FSLP UISSUE                  (slab 4)

The WS64 kernel (grouped_conv_ws_kernel.cu) is the dense
weight-stationary form: tcgen05.mma.ws M32 N256 K16 over 14-row x 16-column strips of a 64-channel group pair,
the B collector reused across the taps, A from shared memory, eight TMEM accumulator sets.  At 16x16 / 32x32 it
is 0.65-0.75x the 16x8-tile kernel's time (forward at the DRAM floor) and bitwise-identical to it; its weight
pack is [C, 288] in its own block order (_ws_idx), cached exactly like the pack-order pack.

The generic kernel was MEASURED at 16x16 and 32x32 (the r16 / r32 regimes of the training workload); 48x48,
64x64, 96x96, 16x24, 32x8 and every other admissible geometry run the same binary over more or fewer 16x8 tiles
per image -- identical per-tile arithmetic (each tile's result is bitwise what that tile produces at 16x16 /
32x32), unmeasured speed.  The extension instantiates those four kernels and nothing else (no plain fprop, no
autograd Function, no cuDNN / fp32 route).  The application's block Functions run these ops
inside their own forward / backward bodies; nothing here records an autograd graph.

Real limits that remain, and what extending each one needs (a new kernel variant certified on hardware, never a
parameter or a list entry):
    * H % 16 != 0 and not 8x8 (4x4, 8x16, 12x12, 20x20): the generic kernel's M = 128 tile is 16 rows of ONE
      image and the IS8 kernel interleaves exactly two 8x8 images.  A 4x4 stage needs a kernel that packs 8 images
      into one M tile (a 6-D TMA box and a new epilogue lane map); an 8xW stage needs the pair layout generalized
      to width W.
    * W % 8 != 0 (W = 12, 20, 24 at H = 8): the tile is 8 columns wide; a partial last column tile needs a masked
      epilogue store (the halo TMA box already zero-fills out-of-bounds columns; the store does not mask).
    * N odd at 8x8: the pair kernel's TMA box carries two images; an odd tail needs a half-pair epilogue path.
    * C % 128 != 0: a slab is 4 groups; a 1- / 2- / 3-group tail slab needs a masked weight box and MMA count.
    * the resource limits above are genuine int32 / descriptor bounds of the kernel TU (far beyond any stage of
      the model: 43,690 columns at C = 3072); lifting the tile bound means int64 epilogue strides (register cost).
    The whole block (forward AND backward) also needs grouped_wgrad's rule -- W % 16 == 0 for the generic
    geometry (wgD_t16's 16x16 tiles) -- so a square stage resolution R trains at R == 8 or R % 16 == 0, and a
    non-square stage at H % 16 == 0 and W % 16 == 0; 32x8 / 16x24 run forward and dgrad only.

Public surface (nothing else is public):
    ext()                                          the extension handle (builds on first use)
    warm(device=None)                              build now + stage the pack-order map on the device
    in_scope(N, C, H, W) -> bool                   the general rule above (pure arithmetic; no extension load)
    gconv32_act(x, w, alpha, key)                  -> a2  = lrelu(conv(x, w), alpha)          bf16 channels_last
    gconv32_dgrad_slope(dz2, w, a1, alpha, key)    -> dz1 = convT(dz2, w) * slope(a1)         bf16 channels_last
    gconv32_conv_slope(x, w, src, alpha, key)      -> q   = conv(x, w) * slope(src)           bf16 channels_last
    invalidate_caches(key=None)
    PACKED_SLOPES = True                          both slope routes accept SignState
    gconv32_act(..., sign_out=mask)                writes the common one-bit mask in its epilogue

Admissibility (every op, BEFORE any launch; errors.UnsupportedOperation, a RuntimeError, names the operand and
the violated rule): x / dz2 must be a CUDA bf16 4-D channels_last tensor whose shape passes in_scope on a cc 10.0
device; w must be bf16 [C, 32, 3, 3] on x's device (the caller rounds the effective weight to bf16 ONCE: no cast
here); alpha must be a finite number in [0, 1]; the slope source (a1 / src) is a validated SignState or bf16 channels_last of x's
shape on x's device.  The binding repeats the geometry and layout checks natively and adds the 16-byte TMA
alignment rule; a failed check there raises before the output is allocated; the kernel TU routes by the same rule
(gconv32_route) and reports a code instead of launching.  Nothing is cast, copied, padded or re-laid-out on the
way to the kernel.

Slope convention: slope = alpha where the bf16 source's SIGN BIT is set (so -0 -> alpha:
the faithful slope of a negative pre-activation that underflowed through alpha * y), else 1.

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

from R3GAN2.kernels.build.runtime import cached_device_cc as _cached_device_cc, cuda_host_compiler_flags as _host_cxx_flags
from R3GAN2.kernels.common import load_kernel_extension as _load_kernel_extension
from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.packed_state import SignState
from R3GAN2.kernels.tensor import (
    StreamReady as _StreamReady, tensor_version as _tensor_version, module_slots as _module_slot_table,
    cache_stamp as _stamp, invalidate as _invalidate_epoch,
)

_HERE = os.path.dirname(os.path.abspath(__file__))

__all__ = ["ext", "warm", "in_scope", "gconv32_act", "gconv32_dgrad_slope",
           "gconv32_conv_slope", "invalidate_caches", "PACKED_SLOPES"]

_CC = (10, 0)
_INT32_MAX = 2 ** 31 - 1
_TMA_STRIDE_LIMIT = 2 ** 40          # bytes: cuTensorMapEncodeTiled's bound on every global stride
_TILE_ROWS, _TILE_COLS = 16, 8       # the generic kernel's output tile (TH x TW of grouped_conv_kernel.cu)

_EXT = None


def ext():
    """Lazy memoized extension handle -- importing this module never compiles; the first kernel USE does.  One
    rank builds, the rest hold (build/coordination build_gate); binaries live in the external content-addressed
    cache."""
    global _EXT
    if _EXT is None:
        _EXT = _load_kernel_extension(
            "grouped_conv_sm100",
            # two-TU split: the kernel TU has ZERO torch headers (torch/extension.h in the kernel TU made ptxas
            # spill 4/8 instantiations at 254 regs, ~1.8x slower)
            [os.path.join(_HERE, "grouped_conv_kernel.cu"),
             os.path.join(_HERE, "grouped_conv_ws_kernel.cu"),
             os.path.join(_HERE, "grouped_conv_binding.cpp")],
            arch="100a",
            extra_cuda_cflags=[*_host_cxx_flags()],   # -ccbin: the one CUDA host-compiler choice (build/runtime)
            tag="gconv32")
    return _EXT


def warm(device=None) -> None:
    """Build (or load from the cache) the extension and stage the pack-order map on ``device`` so the first
    production call compiles nothing and copies nothing host -> device.  ``device`` None = the current CUDA
    device when one exists (a GPU-less prebuild only loads the binary).  A device that is not cc 10.0 raises."""
    ext()
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise UnsupportedOperation(f"gconv32: warm needs a CUDA device, got {device}")
    if device.index is None:                       # the pack caches key on the INDEXED device of the operands
        device = torch.device("cuda", torch.cuda.current_device())
    _check_cc(device)
    _pack_order_on(device)


# ------------------------------------------------------------------------------------------------ admissibility
def _scope_violation(N: int, C: int, H: int, W: int):
    """None when [N, C, H, W] is admissible, else the violated rule (the general rule of the module docstring,
    checked in the order the kernel TU's gconv32_route applies it; pure arithmetic, no extension load)."""
    if N < 1 or C < 1 or H < 1 or W < 1:
        return "every extent must be >= 1 (a TMA tensor map needs nonzero extents)"
    if max(N, C, H, W) > _INT32_MAX:
        return "every extent must fit int32 (kernel arguments / TMA coordinates)"
    if C % 128:
        return "C % 128 == 0 required (group slabs of 4 x 32 channels)"
    if H == 8 and W == 8:
        if N % 2:
            return "N must be even at 8x8 (the image-pair kernel consumes two images per tile)"
    elif H % _TILE_ROWS or W % _TILE_COLS:
        return ("H == W == 8 (the image-pair kernel) or H % 16 == 0 and W % 8 == 0 (the 16x8-tile kernel) "
                "required; no kernel serves this geometry")
    if _TILE_ROWS * W * C > _INT32_MAX:
        return "16 * W * C <= 2^31 - 1 required (the epilogue addresses one 16-row tile with int32 offsets)"
    if H * W * C * 2 >= _TMA_STRIDE_LIMIT:
        return "H * W * C * 2 < 2^40 required (the TMA tensor map's image-stride limit, bytes)"
    return None


def in_scope(N: int, C: int, H: int, W: int) -> bool:
    """The general admissibility rule of the grouped conv (module docstring): C % 128 == 0, N >= 1, and either
    8x8 with N even (the image-pair kernel) or H % 16 == 0 and W % 8 == 0 (the 16x8-tile kernel), within the
    int32 / TMA resource limits.  Pure arithmetic: no extension is loaded and no device is consulted."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    return _scope_violation(N, C, H, W) is None


def _check_cc(device) -> None:
    if _cached_device_cc(device) != _CC:
        raise UnsupportedOperation(f"gconv32: device {device} is cc {_cached_device_cc(device)}; the training "
                                   f"contract runs on cc {_CC} only")


def _check_activation(t, name: str) -> tuple:
    """x / dz2: CUDA bf16 4-D channels_last on a cc 10.0 device, shape in scope.  Returns (N, C, H, W)."""
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise UnsupportedOperation(f"gconv32: {name} must be a CUDA tensor, got {type(t).__name__}"
                                   f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv32: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"gconv32: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")
    N, C, H, W = (int(v) for v in t.shape)
    if not in_scope(N, C, H, W):
        raise UnsupportedOperation(f"gconv32: {name} [N={N}, C={C}, {H}x{W}] is outside the kernels' geometry: "
                                   f"{_scope_violation(N, C, H, W)}")
    _check_cc(t.device)
    return N, C, H, W


def _check_weight(w, x, C: int, name: str = "w") -> None:
    """w: bf16 [C, 32, 3, 3] on x's device (any strides: the pack is one gather in logical order)."""
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.device != x.device:
        raise UnsupportedOperation(f"gconv32: {name} must be a CUDA tensor on {x.device}, got "
                                   f"{type(w).__name__}{'' if not isinstance(w, torch.Tensor) else ' on ' + str(w.device)}")
    if w.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv32: {name} must be bf16 (rounded ONCE by the caller), got {w.dtype}")
    if tuple(w.shape) != (C, 32, 3, 3):
        raise UnsupportedOperation(f"gconv32: {name} must be [C, 32, 3, 3] = [{C}, 32, 3, 3], got {tuple(w.shape)}")


def _check_slope_source(src, x, name: str) -> None:
    """a1 / src: bf16 channels_last, x's shape, x's device."""
    if not isinstance(src, torch.Tensor) or not src.is_cuda or src.device != x.device:
        raise UnsupportedOperation(f"gconv32: {name} must be a CUDA tensor on {x.device}, got "
                                   f"{type(src).__name__}{'' if not isinstance(src, torch.Tensor) else ' on ' + str(src.device)}")
    if src.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"gconv32: {name} must be bf16, got {src.dtype}")
    if tuple(src.shape) != tuple(x.shape) or not src.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"gconv32: {name} must be channels_last of the operand's shape {tuple(x.shape)}, "
                                   f"got shape {tuple(src.shape)} strides {tuple(src.stride())}")


def _check_alpha(alpha) -> float:
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise UnsupportedOperation(f"gconv32: alpha must be a number in [0, 1], got {alpha!r}") from None
    if not (0.0 <= a <= 1.0):          # a NaN fails both comparisons
        raise UnsupportedOperation(f"gconv32: alpha must be in [0, 1], got {a}")
    return a


def _ws_route(N: int, C: int, H: int, W: int) -> bool:
    """Among the admissible geometries (in_scope), the ones the WS64 kernel serves: not 8x8 (the image-pair kernel),
    W % 16 == 0 and C % 64 == 0 (implied by C % 128 == 0).  The binding's ws_route is the same rule."""
    return not (H == 8 and W == 8) and W % 16 == 0 and C % 64 == 0


# All supported geometries use the common one-bit format at both block slope locations.
PACKED_SLOPES = True


# ------------------------------------------------------------------------------------------------ weight packs
_PACK_ORDER: dict = {}       # device -> (int64 [32*288] SMEM-order gather map, StreamReady)
_DIRECT_IDX: dict = {}       # (C, dgrad, device) -> (int64 [C,288] source-index map, StreamReady)
_WS_IDX: dict = {}           # (C, dgrad, device) -> (int64 [C,288] WS64 block-order source-index map, StreamReady)


def _ws_idx(C: int, dgrad: bool, device) -> torch.Tensor:
    """Gather map raw [C,32,3,3] -> the WS64 kernel's packed [C,288]: per group g, 36 blocks of 32 rows x 8 elements
    (block b = 2 ks + kk; ks = 2 (3 ky + kx) + kh the K step; row co the output channel; element e the input channel
    16 kh + 8 kk + e), the K-major layout the kernel's A descriptors read.  dgrad: co <-> ci and the spatial flip
    (convT(., w) == conv(., w')).  Pure index arithmetic, built once per (C, dgrad, device)."""
    key = (C, dgrad, device)
    hit = _WS_IDX.get(key)
    if hit is None:
        o = torch.arange(C * 288, dtype=torch.int64, device=device)
        g, x = o // 9216, o % 9216
        b, v = x // 256, x % 256
        co, e = v // 8, v % 8
        kk, ks = b % 2, b // 2
        kh, tap = ks % 2, ks // 2
        ky, kx = tap // 3, tap % 3
        ci = 16 * kh + 8 * kk + e
        if dgrad:
            co, ci = ci, co
            ky, kx = 2 - ky, 2 - kx
        idx = (((g * 32 + co) * 32 + ci) * 9 + ky * 3 + kx).view(C, 288).contiguous()
        hit = _WS_IDX[key] = (idx, _StreamReady(device))
    hit[1].use(hit[0])
    return hit[0]


def _pack_order_on(device) -> torch.Tensor:
    hit = _PACK_ORDER.get(device)
    if hit is None:
        hit = _PACK_ORDER[device] = (ext().pack_order().to(device), _StreamReady(device))
    hit[1].use(hit[0])
    return hit[0]


def _direct_idx(C: int, dgrad: bool, device) -> torch.Tensor:
    """Direct gather map raw [C,32,3,3] -> packed [C,288], derived by running the transform chain on an arange
    tensor: exact by construction, built once per (C, dgrad, device).  Turns every pack into one torch.take
    (single gather kernel) instead of permute/reshape/flip/index_select chains with materialized intermediates."""
    key = (C, dgrad, device)
    hit = _DIRECT_IDX.get(key)
    if hit is None:
        order = _pack_order_on(device)
        src = torch.arange(C * 288, dtype=torch.int64, device=device).view(C, 32, 3, 3)
        if dgrad:
            src = (src.view(C // 32, 32, 32, 3, 3).transpose(1, 2)
                      .flip(3, 4).reshape(C, 32, 3, 3))
        s288 = src.permute(0, 2, 3, 1).reshape(C // 32, 32 * 288)
        idx = s288.index_select(1, order).reshape(C, 288).contiguous()
        hit = _DIRECT_IDX[key] = (idx, _StreamReady(device))
    hit[1].use(hit[0])                   # built on another stream: order after it and pin the storage
    return hit[0]


_pack_cache = _WeakTensorKeyDictionary()     # weak keys: id()-reuse of collected tensors aliased a plain id-dict
_dgrad_cache = _WeakTensorKeyDictionary()
_pack_ws_cache = _WeakTensorKeyDictionary()      # the WS64 kernel's packs (its own block order)
_dgrad_ws_cache = _WeakTensorKeyDictionary()


def _tensor_caches(dgrad: bool, ws: bool):
    return (_dgrad_ws_cache if dgrad else _pack_ws_cache) if ws else (_dgrad_cache if dgrad else _pack_cache)


def _pack(w: torch.Tensor, ws: bool = False) -> torch.Tensor:
    # [C,32,3,3] -> [C,288] (k = c + 32*dx + 96*dy) -> SMEM byte order (pack-order kernels), or the WS64 block order
    ver = _tensor_version(w)                     # None: an inference tensor, never cached
    cache = _tensor_caches(False, ws)
    hit = cache.get(w) if ver is not None else None
    if hit is not None and hit[0] == ver and hit[3] == _stamp(w):      # version AND invalidation epoch
        hit[2].use(hit[1])
        return hit[1]
    C = w.size(0)
    packed = torch.take(w, _ws_idx(C, False, w.device) if ws else _direct_idx(C, False, w.device))
    if ver is not None:
        cache[w] = (ver, packed, _StreamReady(w.device), _stamp(w))
    return packed


def _pack_dgrad(w: torch.Tensor, ws: bool = False) -> torch.Tensor:
    """Pack for the transposed conv: convT(., w) == conv(., w').

    Per group g: w'[a, b, ky, kx] = w[b, a, 2-ky, 2-kx] (co<->ci transpose + spatial flip).  Same kernel binary,
    different pack.  Cached on (w, version); one cache per (route, transform)."""
    ver = _tensor_version(w)
    cache = _tensor_caches(True, ws)
    hit = cache.get(w) if ver is not None else None
    if hit is not None and hit[0] == ver and hit[3] == _stamp(w):      # version AND invalidation epoch
        hit[2].use(hit[1])
        return hit[1]
    C = w.size(0)
    packed = torch.take(w, _ws_idx(C, True, w.device) if ws else _direct_idx(C, True, w.device))
    if ver is not None:
        cache[w] = (ver, packed, _StreamReady(w.device), _stamp(w))
    return packed


_MODULE_PACKS = weakref.WeakKeyDictionary()   # key object -> [sig, fwd_pack, dgrad_pack] of the ROUTED kernel; entries die with the key
_MODULE_SLOTS = weakref.WeakKeyDictionary()   # module -> ((owner._parameters / ._buffers dict, name), ...): the SLOTS


def _module_slots(m) -> tuple:
    """The parameter / buffer slots of a module tree, cached per module (tensor.module_slots: ONE implementation
    shared with ffn_block's frozen-operand key).  _module_sig reads the CURRENT tensor out of each slot, so a
    REPLACED Parameter is seen as a new object with its own data_ptr / version, and a REPLACED SUBMODULE at any
    depth rebuilds the table.  Only parameters / buffers added to or removed from an existing module need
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
        for c in (_pack_cache, _dgrad_cache, _pack_ws_cache, _dgrad_ws_cache):
            c.clear()
        return
    _MODULE_PACKS.pop(key, None)
    _MODULE_SLOTS.pop(key, None)
    ts = (list(key.parameters()) if hasattr(key, "parameters") else []) + (list(key.buffers()) if hasattr(key, "buffers") else [])
    for p in ts:                                                            # tensor-keyed packs of its parameters AND buffers
        for c in (_pack_cache, _dgrad_cache, _pack_ws_cache, _dgrad_ws_cache):
            c.pop(p, None)


def _pack_keyed(w: torch.Tensor, key, dgrad: bool, ws: bool = False) -> torch.Tensor:
    """Pack with an optional stable cache key.  A derived (normalized, gain-folded) weight is a FRESH tensor every
    call, so the identity-keyed cache misses every production call (measured 21/35 us per fwd/dgrad pack,
    ~3.9 ms/step).  Keying on the owning key object + parameter version signature makes repeated calls within a
    step hit and invalidates exactly on weight updates.

    ``key``: the owning module / key object (anything with parameters() and buffers()), or ``(key, config)`` where
    config is every plain value the derived weight depends on besides the key's tensors (gain, centering, ...),
    or None (tensor-keyed cache only).
    ``ws``: the WS64 kernel's block-order pack instead of the pack-order one; the route is part of the entry's
    signature, so a key used at two geometries rebuilds its packs on every switch but never mixes them.
    CONTRACT: same key tensor versions (+ w shape / dtype + config) => same derived weight."""
    module, cfg = key if isinstance(key, tuple) else (key, None)
    if module is None:
        return _pack_dgrad(w, ws) if dgrad else _pack(w, ws)
    msig = _module_sig(module)
    if msig is None or w.is_inference():          # inference tensors: no version counters to key on
        return _pack_dgrad(w, ws) if dgrad else _pack(w, ws)
    sig = msig + (tuple(w.shape), w.dtype, cfg, _stamp(module), bool(ws))   # + the invalidation epoch of the key, + the route
    ent = _MODULE_PACKS.get(module)
    if ent is None or ent[0] != sig:
        ent = [sig, None, None]
        _MODULE_PACKS[module] = ent
    i = 2 if dgrad else 1
    if ent[i] is None:
        ent[i] = ((_pack_dgrad(w, ws) if dgrad else _pack(w, ws)), _StreamReady(w.device))
    ent[i][1].use(ent[i][0])            # a hit from another stream waits for the pack and pins its storage
    return ent[i][0]


# ------------------------------------------------------------------------------------------------ the three ops
def gconv32_act(x: torch.Tensor, w: torch.Tensor, alpha: float = 0.2, key=None, *, sign_out=None) -> torch.Tensor:
    """a2 = lrelu(conv3x3(x, w), alpha): the block's L2 stage with the activation gain already folded into w.

    x bf16 channels_last [N, C, R, R] (in_scope), w bf16 [C, 32, 3, 3] (the effective L2 weight rounded once),
    alpha in [0, 1], key = the pack-cache key (see _pack_keyed) or None.  Returns bf16 channels_last, one
    rounding after the fp32 lrelu.  Raises UnsupportedOperation before any launch on any inadmissible operand.
    No autograd: the caller's Function owns the backward (gconv32_dgrad_slope + grouped_wgrad.gconv_wgrad)."""
    N, C, H, W = _check_activation(x, "x")
    _check_weight(w, x, C)
    a = _check_alpha(alpha)
    ws = _ws_route(N, C, H, W)
    if sign_out is not None:
        if not (torch.is_tensor(sign_out) and sign_out.device == x.device and sign_out.dtype is torch.uint8
                and sign_out.is_contiguous() and sign_out.numel() == N*C*H*W//8 and sign_out.data_ptr()%16 == 0):
            raise UnsupportedOperation("gconv32: sign_out must be aligned contiguous uint8 [C/64][N*H*W][8] on x's device")
    return ext().fprop_act(x, _pack_keyed(w, key, False, ws), a, sign_out)


def gconv32_dgrad_slope(dz2: torch.Tensor, w: torch.Tensor, a1: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """dz1 = convT(dz2, w) * slope(a1), one kernel (the L2 backward of the block).

    dz2 = the gradient wrt the L2 pre-activation (bf16 channels_last, in_scope), w = the RAW-ORDER effective L2
    weight bf16 [C, 32, 3, 3] (the dgrad transform + pack happen here, cached), a1 = the block's post-activation-1
    tensor (bf16 channels_last, dz2's shape).  slope from a1's SIGN BIT: alpha at -0 (a1 == -0 only arises when
    y1 < 0 underflowed through alpha * y1, so alpha is the faithful slope), 1 at +0 (torch's leaky_relu_backward
    uses > 0 and gives alpha at +0, so a torch reference must mask exact-zero sites).
    Raises UnsupportedOperation before any launch on any inadmissible operand."""
    N, C, H, W = _check_activation(dz2, "dz2")
    _check_weight(w, dz2, C)
    bits = a1.use(tuple(dz2.shape), dz2.device) if isinstance(a1, SignState) else None
    if bits is None:
        _check_slope_source(a1, dz2, "a1")
    a = _check_alpha(alpha)
    ws = _ws_route(N, C, H, W)
    if bits is not None:
        return ext().fprop_slope_mask(dz2, _pack_keyed(w, key, True, ws), a, bits, a1.kind)
    return ext().fprop_slope(dz2, _pack_keyed(w, key, True, ws), a, a1)


def gconv32_conv_slope(x: torch.Tensor, w: torch.Tensor, src: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """q = conv3x3(x, w) * slope(src), one kernel: the slope epilogue with the FORWARD pack (the explicit VJP's q
    step, q = conv(p, w2) * slope(y2)).  slope = 1 where src's sign bit is clear, else alpha (src == -0 -> alpha).
    Operands as gconv32_dgrad_slope (src takes a1's role).  Raises UnsupportedOperation before any launch on any
    inadmissible operand."""
    N, C, H, W = _check_activation(x, "x")
    _check_weight(w, x, C)
    bits = src.use(tuple(x.shape), x.device) if isinstance(src, SignState) else None
    if bits is None:
        _check_slope_source(src, x, "src")
    a = _check_alpha(alpha)
    ws = _ws_route(N, C, H, W)
    if bits is not None:
        return ext().fprop_slope_mask(x, _pack_keyed(w, key, False, ws), a, bits, src.kind)
    return ext().fprop_slope(x, _pack_keyed(w, key, False, ws), a, src)
