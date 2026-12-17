# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""R3GAN2/kernels/sm120/grouped_conv.py -- the grouped 3x3 convolution surface of the fused block on the RTX PRO 6000
Blackwell (cc 12.0, L2): gconv32_act / gconv32_dgrad_slope / gconv32_conv_slope on the TMA-halo + mma.sync kernel of
grouped_conv_kernel.cu, with a DETERMINISTIC configuration rule.

Kernel: the sm100 design ported to cc 12.0 (no tcgen05 / TMEM there): the TMA halo loader (domain_offset zero-fill
IS the padding) feeds an mma.sync m16n8k16 + ldmatrix core with register accumulators; group width 32, stride 1,
pad 1, NHWC (channels_last) bf16, fp32 accumulation, fp32 epilogue, ONE bf16 rounding at the store;
the same binary serves the forward and the transposed convolution (host-side weight transform + pack,
tensor.pack_gconv_dgrad).  Two fused epilogues: lrelu (the activation route, EPI 1) and the sign-bit slope multiply
(the dgrad-slope and conv-slope routes, EPI 2).  No plain fprop, no sign bitmap, no autograd Function, no cuDNN /
fp32 / torch route: the block's Functions run these ops inside their own bodies.

Admissibility is a GENERAL rule on the dimensions (no list of resolutions, no fallback, no autotuning):

    in_scope(N, C, H, W)  <=>  N >= 1, C % 128 == 0 (the slab rule: the GS = 2 configuration consumes 64 channels
                                   per CTA and the package-wide contract is 4 x 32), and
                                   (H == 8 and W == 8 and N % 2 == 0)     the image-PAIR path (IS8: two 8x8 images
                                                                          interleave in one 16x8 tile; H == 8 with
                                                                          W != 8 has no kernel on either path)
                                or (H % 16 == 0 and W % 8 == 0)           the 16x8-tile path (TH = 16, TW = 8)
                               within the kernel TU's resource limits: every extent <= 2^31 - 1 (int kernel
                               arguments / TMA coordinates), 16 * W * C <= 2^31 - 1 (the epilogue addresses one
                               16-row tile through int strides C and W * C) and H * W * C * 2 < 2^40 (the TMA
                               tensor map's image stride, bytes)

The configuration RULE of one route ("act" / "slope") and geometry is ``gconv_config(route, N, C, H, W) -> str``,
a function of the path (pair / generic), the pixel count and the width, seeded by the measured winner cells of the
retired backend (WINNERS keyed (op, H, W, C) measured at batch
128 and 1024 -- flushed medians -- at 8x8 / 16x16 / 32x32 / 64x64 x C 1024 / 2048, and WINNERS_N: the batch-512
SUSTAINED re-sweep of 2026-09-10 on the 300 W Max-Q, the production regime)
and extended to the whole domain by the nearest measured cell (log-midpoints: 512 pixels between 16x16 and 32x32,
C = 1448 between 1024 and 2048):

    act   (gconv32_act)                pair path (8x8): gc_tma_g1w4_s2_kbst at both widths
                                       generic: 16x16 C 1024 -> gc_tma_g1w4_s2_kbst (the batch-512 sustained sweep
                                                kept this pin: no configuration beat it by > 1.5 %);
                                                16x16 C 2048, 32x32 and 64x64 at both widths -> gc_tma_g2w8_s2_kbst
                                       rule: pair -> g1w4; H * W <= 512 and C <= 1448 -> g1w4; otherwise g2w8
    slope (dgrad_slope / conv_slope)   pair path (8x8): gc_tma_g1w4_s2_kbst at both widths
                                       generic: 16x16 C 1024 -> gc_tma_g2w8_s2_kbst (the batch-512 SUSTAINED winner,
                                                656 -> 619 us, -5.7 %, shipped 2026-09-10 and bitwise; the
                                                flushed-median pin at batch 128 / 1024 was g1w4); every other
                                                generic cell -> gc_tma_g2w8_s2_kbst
                                       rule: pair -> g1w4; otherwise g2w8
    (gc_tma_g1w4_s2_kbst: 1 group per slab, 4 warps, 2 TMA stages, 44 KB, 2 CTAs/SM -- latency-friendly;
     gc_tma_g2w8_s2_kbst: 2 groups per slab, 8 warps, 2 TMA stages, 88 KB, 1 CTA/SM -- the r16+ workhorse.
     GS = 4 slabs (sm100's big configuration) do not fit cc 12.0's 99 KB opt-in shared memory.)
    Unmeasured regions (48x48, 16x32, 32x8, C 1152 .. 3072, ...) take the same rule; every configuration runs the
    same per-tile arithmetic over more or fewer 16x8 tiles (each tile's result is what that tile produces at the
    measured cells), unmeasured speed.  The rule never names a configuration the device cannot hold (both fit
    99 KB) and never declines a geometry in_scope admits: the extension's own can() of the selected configuration
    must agree, or the call raises rather than trying another one.

Real limits that remain, and what extending each one needs (a new kernel variant certified on hardware, never a
parameter or a list entry):
    * H % 16 != 0 and not 8x8 (4x4, 8x16, 12x12): the tile is 16 rows of ONE image (TH = 16) and the pair path
      interleaves exactly two 8x8 images; a 4x4 stage needs an 8-image tile and a new epilogue lane map, an 8xW
      stage the pair layout generalized to width W.
    * W % 8 != 0 (12, 20, 24): the tile is 8 columns wide (TW = 8); a partial last column tile needs a masked
      epilogue store (the halo TMA box already zero-fills out-of-bounds columns; the store does not mask).
    * N odd at 8x8: the pair path's TMA box carries two images; an odd tail needs a half-pair epilogue.
    * C % 128 != 0: the binding's slab rule (g1w4 itself needs C % 32, g2w8 C % 64; the package-wide rule keeps
      the same block admissible on every architecture).
    * the resource limits above are genuine int32 / descriptor bounds of the kernel TU (far beyond any stage of the
      model: at C = 3072, W <= 43,690); lifting the tile bound means int64 epilogue strides (register cost).
    The whole block (forward AND backward) also needs grouped_wgrad's rule, which is the SAME geometry here (the
    wgrad kernel shares the halo loader and the TW = 8 tile), so every geometry in_scope admits trains.

Public surface (nothing else is public):
    ext()                                          the extension handle (builds on first use; one extension holds
                                                   the conv AND the wgrad kernels: grouped_wgrad.build_extension
                                                   returns the same handle)
    warm(device=None)                              build now (a GPU-less prebuild only loads the binary)
    in_scope(N, C, H, W) -> bool                   the general rule above (pure arithmetic; no extension load)
    gconv_config(route, N, C, H, W) -> str         the designated configuration (raises outside the domain)
    gconv32_act(x, w, alpha, key)                  -> a2  = lrelu(conv(x, w), alpha)          bf16 channels_last
    gconv32_dgrad_slope(dz2, w, a1, alpha, key)    -> dz1 = convT(dz2, w) * slope(a1)         bf16 channels_last
    gconv32_conv_slope(x, w, src, alpha, key)      -> q   = conv(x, w) * slope(src)           bf16 channels_last
    invalidate_caches(key=None)

Admissibility (every op, BEFORE any launch; errors.UnsupportedOperation names the operand and the violated rule):
x / dz2 must be a CUDA bf16 4-D channels_last tensor whose shape passes in_scope on a cc 12.0 device; w must be
bf16 [C, 32, 3, 3] on x's device (the caller rounds the effective weight to bf16 ONCE: no cast here); alpha must
be a finite number in [0, 1] (the kernel's fmaxf(v, alpha * v) lrelu identity); the slope source (a1 / src) must
be bf16 channels_last of x's shape on x's device.  The binding repeats the geometry and layout checks natively and
adds the 16-byte TMA alignment rule; nothing is cast, copied, padded or re-laid-out on the way to the kernel.

Slope convention: slope = alpha where the bf16 source's SIGN BIT is set (so -0 -> alpha: the
faithful slope of a negative pre-activation that underflowed through alpha * y), else 1.

Caches (the sm100 pattern): the weight packs keyed on a tensor (+ version) or on a key object
(+ its parameter signature; ``key`` is the block's ``(operands.L2Key, config)``) also record
tensor.cache_stamp(key) and miss when the global epoch or the key's epoch moved (tensor.invalidate);
invalidate_caches() here bumps those epochs and drops the entries.  Every cached tensor carries a
tensor.StreamReady record so a hit from another stream orders after the producing stream and pins the storage.
"""
from __future__ import annotations

import weakref

import torch
from torch.utils.weak import WeakTensorKeyDictionary as _WeakTensorKeyDictionary

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm120 import ARCH
from R3GAN2.kernels.sm120 import build as _build
from R3GAN2.kernels.tensor import (
    StreamReady as _StreamReady, cache_stamp as _stamp, invalidate as _invalidate_epoch,
    module_slots as _module_slot_table, tensor_version as _tensor_version,
)

__all__ = ["ext", "warm", "in_scope", "gconv_config", "gconv32_act", "gconv32_dgrad_slope", "gconv32_conv_slope",
           "invalidate_caches", "scope_violation", "RULE", "ROUTES", "CONFIGS", "CONFIGS_USED", "WGRAD_CONFIGS"]

_WHAT = f"gconv32_{ARCH}"
_INT32_MAX = 2 ** 31 - 1
_TMA_STRIDE_LIMIT = 2 ** 40          # bytes: cuTensorMapEncodeTiled's bound on every global stride
_TILE_ROWS, _TILE_COLS = 16, 8       # TH x TW of grouped_conv_kernel.cu (the generic path)
_SMALL_PIXELS = 512                  # the log-midpoint between the measured 16x16 (256) and 32x32 (1024) cells
_NARROW_C = 1448                     # the log-midpoint between the measured C 1024 and C 2048 cells
ROUTES = ("act", "slope")

# The configuration table of grouped_conv_kernel.cu, in index order (verified at load), and the wgrad table.
G1W4 = "gc_tma_g1w4_s2_kbst"
G2W8 = "gc_tma_g2w8_s2_kbst"
CONFIGS = (G1W4, G2W8)
CONFIGS_USED = (G1W4, G2W8)          # every configuration RULE can return (load-time check)
WGRAD_CONFIGS = ("wg_w6_s2",)        # grouped_wgrad.CONFIGS: the same extension holds it


# ------------------------------------------------------------------------------------------------ the extension
def ext():
    """Lazy memoized extension handle -- importing this module never compiles; the first kernel USE does (or
    warm()).  One rank builds, the rest hold (build/coordination build_gate); binaries live in the external
    content-addressed cache.  The extension's configuration tables must be exactly
    the production tables (a disagreement is a package defect and raises)."""
    mod = _build.gconv_extension()
    names = tuple(mod.names())
    if names != CONFIGS:
        raise RuntimeError(f"{_WHAT}: the extension's configuration table {names} is not the production table {CONFIGS}")
    wnames = tuple(mod.wgrad_names())
    if wnames != WGRAD_CONFIGS:
        raise RuntimeError(f"{_WHAT}: the extension's wgrad table {wnames} is not the production table {WGRAD_CONFIGS}")
    return mod


def warm(device=None) -> None:
    """Build (or load from the cache) the extension so the first production call compiles nothing.  ``device``
    None = the current CUDA device when one exists (a GPU-less prebuild only loads the binary).  A device that is
    not cc 12.0 raises."""
    ext()
    if device is None:
        if not torch.cuda.is_available():
            return
        device = torch.device("cuda", torch.cuda.current_device())
    device = torch.device(device)
    if device.type != "cuda":
        raise UnsupportedOperation(f"{_WHAT}: warm needs a CUDA device, got {device}")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    _build.check_device(device, f"{_WHAT}.warm")


# ------------------------------------------------------------------------------------------------ admissibility
def scope_violation(N: int, C: int, H: int, W: int):
    """None when [N, C, H, W] is admissible, else the violated rule (the general rule of the module docstring;
    pure arithmetic, no extension load, no device)."""
    if N < 1 or C < 1 or H < 1 or W < 1:
        return "every extent must be >= 1 (a TMA tensor map needs nonzero extents)"
    if max(N, C, H, W) > _INT32_MAX:
        return "every extent must fit int32 (kernel arguments / TMA coordinates)"
    if C % 128:
        return "C % 128 == 0 required (the slab rule: 4 x 32 channels)"
    if H == 8 and W == 8:
        if N % 2:
            return "N must be even at 8x8 (the image-pair path consumes two images per tile)"
    elif H % _TILE_ROWS or W % _TILE_COLS:
        return ("H == W == 8 (the image-pair path) or H % 16 == 0 and W % 8 == 0 (the 16x8-tile path) required; no "
                "kernel serves this geometry (H == 8 needs W == 8)")
    if _TILE_ROWS * W * C > _INT32_MAX:
        return "16 * W * C <= 2^31 - 1 required (the epilogue addresses one 16-row tile with int32 offsets)"
    if H * W * C * 2 >= _TMA_STRIDE_LIMIT:
        return "H * W * C * 2 < 2^40 required (the TMA tensor map's image-stride limit, bytes)"
    return                                  # admissible: no violation (the ONLY None this module's rules produce)


def in_scope(N: int, C: int, H: int, W: int) -> bool:
    """The general admissibility rule of the grouped conv (module docstring): C % 128 == 0, N >= 1, and either
    8x8 with N even (the image-pair path) or H % 16 == 0 and W % 8 == 0 (the 16x8-tile path), within the int32 /
    TMA resource limits.  Pure arithmetic: no extension is loaded and no device is consulted."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    return scope_violation(N, C, H, W) is None


def _require_scope(N: int, C: int, H: int, W: int) -> None:
    why = scope_violation(N, C, H, W)
    if why is not None:
        raise UnsupportedOperation(f"{_WHAT}: [N={N}, C={C}, {H}x{W}] is outside the kernels' geometry: {why}")


# ------------------------------------------------------------------------------------------------ the rule
def _rule_sm120(route: str, N: int, C: int, H: int, W: int) -> str:
    """The Max-Q rule (module docstring): by path, pixel count and width."""
    if H == 8 and W == 8:                                   # the image-pair path: both routes
        return G1W4
    if route == "act" and H * W <= _SMALL_PIXELS and C <= _NARROW_C:
        return G1W4                                         # the 16x16 / C 1024 act cell
    return G2W8                                             # the generic workhorse (every slope cell)


RULE = _rule_sm120


def gconv_config(route: str, N: int, C: int, H: int, W: int) -> str:
    """The designated configuration of ``route`` ("act" / "slope") at the geometry [N, C, H, W] (module
    docstring).  Raises UnsupportedOperation for an unknown route or a geometry outside in_scope; pure arithmetic
    (no extension, no device)."""
    if route not in ROUTES:
        raise UnsupportedOperation(f"{_WHAT}: unknown route {route!r} (act / slope)")
    N, C, H, W = int(N), int(C), int(H), int(W)
    _require_scope(N, C, H, W)
    return RULE(route, N, C, H, W)


def _index(route: str, N: int, C: int, H: int, W: int) -> int:
    """The extension index of the configuration the rule named, after the extension's own can() (the same
    geometry rule and the configuration's shared-memory budget) agreed; a disagreement raises -- no other
    configuration is tried.  Runs BEFORE the output is allocated."""
    name = gconv_config(route, N, C, H, W)
    i = CONFIGS.index(name)
    if not ext().can(i, N, C, H, W):
        raise UnsupportedOperation(f"{_WHAT}: configuration {name} is rejected by the extension's can() for "
                                   f"[N={N}, C={C}, {H}x{W}] (its geometry / shared-memory rule disagrees with this "
                                   f"module's; no other configuration is tried)")
    return i


# ------------------------------------------------------------------------------------------------ operand checks
def _check_activation(t, name: str) -> tuple:
    """x / dz2: CUDA bf16 4-D channels_last on a cc 12.0 device, shape in scope.  Returns (N, C, H, W)."""
    if not isinstance(t, torch.Tensor) or not t.is_cuda:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be a CUDA tensor, got {type(t).__name__}"
                                   f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
    if t.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be bf16, got {t.dtype}")
    if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"{_WHAT}: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                   f"{tuple(t.shape)} strides {tuple(t.stride())}")
    N, C, H, W = (int(v) for v in t.shape)
    _require_scope(N, C, H, W)
    _build.check_device(t.device, _WHAT)
    return N, C, H, W


def _check_weight(w, x, C: int, name: str = "w") -> None:
    """w: bf16 [C, 32, 3, 3] on x's device (any strides: the pack is one gather in logical order)."""
    if not isinstance(w, torch.Tensor) or not w.is_cuda or w.device != x.device:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be a CUDA tensor on {x.device}, got "
                                   f"{type(w).__name__}{'' if not isinstance(w, torch.Tensor) else ' on ' + str(w.device)}")
    if w.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be bf16 (rounded ONCE by the caller), got {w.dtype}")
    if tuple(w.shape) != (C, 32, 3, 3):
        raise UnsupportedOperation(f"{_WHAT}: {name} must be [C, 32, 3, 3] = [{C}, 32, 3, 3], got {tuple(w.shape)}")


def _check_slope_source(src, x, name: str) -> None:
    """a1 / src: bf16 channels_last, x's shape, x's device."""
    if not isinstance(src, torch.Tensor) or not src.is_cuda or src.device != x.device:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be a CUDA tensor on {x.device}, got "
                                   f"{type(src).__name__}{'' if not isinstance(src, torch.Tensor) else ' on ' + str(src.device)}")
    if src.dtype is not torch.bfloat16:
        raise UnsupportedOperation(f"{_WHAT}: {name} must be bf16, got {src.dtype}")
    if tuple(src.shape) != tuple(x.shape) or not src.is_contiguous(memory_format=torch.channels_last):
        raise UnsupportedOperation(f"{_WHAT}: {name} must be channels_last of the operand's shape {tuple(x.shape)}, "
                                   f"got shape {tuple(src.shape)} strides {tuple(src.stride())}")


def _check_alpha(alpha) -> float:
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise UnsupportedOperation(f"{_WHAT}: alpha must be a number in [0, 1], got {alpha!r}") from None
    if not (0.0 <= a <= 1.0):          # a NaN fails both comparisons
        raise UnsupportedOperation(f"{_WHAT}: alpha must be in [0, 1], got {a}")
    return a


# ------------------------------------------------------------------------------------------------ weight packs
_DIRECT_IDX: dict = {}       # (C, dgrad, device) -> (int64 [C, 288] source-index map, StreamReady)


def _direct_idx(C: int, dgrad: bool, device) -> torch.Tensor:
    """Direct gather map raw [C, 32, 3, 3] -> packed [C, 288] (k = ci + 32*kx + 96*ky =
    the kernel TU's weight order; the dgrad map applies the per-group co<->ci transpose + rot180 first), derived
    by running the transform chain on an arange tensor: exact by construction, built once per (C, dgrad, device).
    Every pack is then ONE torch.take (a single gather kernel) instead of a permute / reshape / flip chain."""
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
    shared with the block's frozen-operand key).  _module_sig reads the CURRENT tensor out of each slot, so a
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
            return                          # no version signature: the caller must not cache on this key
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

    ``key``: the owning module / key object (anything with parameters() and buffers()), or ``(key, config)`` where
    config is every plain value the derived weight depends on besides the key's tensors (gain, centering, ...),
    or None (tensor-keyed cache only).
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


# ------------------------------------------------------------------------------------------------ the three ops
def gconv32_act(x: torch.Tensor, w: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """a2 = lrelu(conv3x3(x, w), alpha): the block's L2 stage with the activation gain already folded into w.

    x bf16 channels_last [N, C, H, W] (in_scope), w bf16 [C, 32, 3, 3] (the effective L2 weight rounded once),
    alpha in [0, 1], key = the pack-cache key (see _pack_keyed) or None.  Returns bf16 channels_last, one
    rounding after the fp32 lrelu.  Raises UnsupportedOperation before any launch on any inadmissible operand.
    No autograd: the caller's Function owns the backward (gconv32_dgrad_slope + grouped_wgrad.gconv_wgrad)."""
    N, C, H, W = _check_activation(x, "x")
    _check_weight(w, x, C)
    a = _check_alpha(alpha)
    i = _index("act", N, C, H, W)
    wpk = _pack_keyed(w, key, False)
    out = torch.empty_like(x, memory_format=torch.channels_last)
    ext().run_act(i, x, wpk, out, a)
    return out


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
    _check_slope_source(a1, dz2, "a1")
    a = _check_alpha(alpha)
    i = _index("slope", N, C, H, W)
    wpk = _pack_keyed(w, key, True)
    out = torch.empty_like(dz2, memory_format=torch.channels_last)
    ext().run_slope(i, dz2, wpk, out, a1, a)
    return out


def gconv32_conv_slope(x: torch.Tensor, w: torch.Tensor, src: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
    """q = conv3x3(x, w) * slope(src), one kernel: the slope epilogue with the FORWARD pack (the explicit VJP's q
    step, q = conv(p, w2) * slope(y2)).  slope = 1 where src's sign bit is clear, else alpha (src == -0 -> alpha).
    Operands as gconv32_dgrad_slope (src takes a1's role).  Raises UnsupportedOperation before any launch on any
    inadmissible operand."""
    N, C, H, W = _check_activation(x, "x")
    _check_weight(w, x, C)
    _check_slope_source(src, x, "src")
    a = _check_alpha(alpha)
    i = _index("slope", N, C, H, W)
    wpk = _pack_keyed(w, key, False)
    out = torch.empty_like(x, memory_format=torch.channels_last)
    ext().run_slope(i, x, wpk, out, src, a)
    return out
