# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""sm89 (Ada, cc 8.9) grouped 3x3 convolution surface of the fused block (L2): gconv32_act / gconv32_dgrad_slope /
gconv32_conv_slope on the cp.async + mma.sync kernel of gconv_kernel.cu, with a DETERMINISTIC configuration rule.
The shared implementation of the sm8x family: ``GroupedConv`` binds one target + one rule; sm86 /
sm80 instantiate it with theirs.

Kernel: group width 32, stride 1, pad 1, NHWC (channels_last) bf16, fp32 accumulation, fp32 epilogue, ONE bf16
rounding at the store; the same binary serves the forward and the transposed convolution (host-side weight
transform + pack, tensor.pack_gconv_dgrad).  Two fused epilogues: lrelu (the activation route, EPI 1) and the
sign-bit slope multiply (the dgrad-slope and conv-slope routes, EPI 2).  No plain fprop, no sign bitmap, no
autograd Function, no cuDNN / fp32 / torch route: the block's Functions run these ops inside their own bodies.

Admissibility is a GENERAL rule on the dimensions (no list of resolutions, no fallback, no autotuning):

    in_scope(N, C, H, W)  <=>  N >= 1, C % 128 == 0 (the binding's slab rule: 4 x 32 channels), and
                                   (H == 8 and W == 8 and N % 2 == 0)     the image-PAIR path (IS8: two 8x8 images
                                                                          interleave in one 16x8 tile)
                                or (H % 16 == 0 and W % 8 == 0)           the 16x8-tile path (TH = 16, TW = 8)
                               within the kernel TU's int32 limits: every extent <= 2^31 - 1 (int kernel arguments),
                               (16 * W + 9) * C <= 2^31 - 1 (the loader's per-chunk offsets relative to the tile
                               origin are int32: the largest is 16 halo rows + 8 halo columns + the channel offset),
                               and W * C <= 2^31 - 1 (the output tensor's row stride is an int)

The configuration RULE of one route ("act" / "slope") and geometry is ``gconv_config(route, N, C, H, W) -> str``:
a function of the path (pair / generic) and the batch, seeded by the measured winner cells and extended to the
whole domain by the nearest measured band (log-midpoint 512 between the measured batches 256 and 1024; channels
other than 1024 and resolutions other than 8 / 16 / 32 take the band of their path).  The rule never names a
configuration the target cannot hold (a resource rule: the configuration's shared storage must fit the target's
per-block limit; the four 112-160 KB configurations exist in the sm80 build only) and never declines a geometry
in_scope admits: the extension's own can() of the selected configuration must agree, or the call raises rather
than trying another one.

sm89 seed (L40S; 1x cells C = 1024 at batch 1024 and the
batch-256 SUSTAINED re-sweep of 2026-09-09 (the 4-warp configs beat the batch-1024 pins by
3-15 %: fewer tiles per launch shift the winner to more, smaller CTAs)):
    pair path (8x8)   : N <= 512: act gc_g1w4_s2, slope gc_g2w8_s2 ;  N > 512: gc_g2w8_s2 (both)
    generic (16x16, 32x32): N <= 512: gc_g1w4_s3 (both)          ;  N > 512: gc_g2w8_s2 (both)
    (gc_g1w4_sK: 1 group per slab, 4 warps, K stages, 2 CTAs/SM; gc_g2w8_s2: 2 groups, 8 warps, 2 stages, 87 KB,
    1 CTA/SM -- the workhorse of both measured parts)

Real limits that remain, and what extending each one needs (a new kernel variant certified on hardware):
    * H % 16 != 0 and not 8x8 (4x4, 8x16, 12x12): the tile is 16 rows of ONE image (TH = 16) and the pair path
      interleaves exactly two 8x8 images; a 4x4 stage needs an 8-image tile and a new epilogue lane map.
    * W % 8 != 0 (12, 20, 24): the tile is 8 columns wide (TW = 8); a partial last column tile needs a masked
      epilogue store (the cp.async zero-fill already covers out-of-bounds halo columns; the store does not mask).
    * N odd at 8x8: the pair path carries two images per tile; an odd tail needs a half-pair epilogue.
    * C % 128 != 0: the binding's slab rule (the GS = 2 configurations consume 64 channels per CTA; the extension
      checks C % 128 for every configuration).
    * the int32 limits above are genuine bounds of the kernel TU (far beyond any stage of the model: at C = 3072,
      W <= 43,690); lifting them means int64 loader offsets (register cost).

Public surface (nothing else is public):
    ext()                                          the extension handle (builds on first use)
    warm(device=None)                              build now (a GPU-less prebuild only loads the binary)
    in_scope(N, C, H, W) -> bool                   the general rule above (pure arithmetic; no extension load)
    gconv_config(route, N, C, H, W) -> str         the designated configuration (raises outside the domain)
    gconv32_act(x, w, alpha, key)                  -> a2  = lrelu(conv(x, w), alpha)          bf16 channels_last
    gconv32_dgrad_slope(dz2, w, a1, alpha, key)    -> dz1 = convT(dz2, w) * slope(a1)         bf16 channels_last
    gconv32_conv_slope(x, w, src, alpha, key)      -> q   = conv(x, w) * slope(src)           bf16 channels_last
    invalidate_caches(key=None)

Admissibility (every op, BEFORE any launch; errors.UnsupportedOperation names the operand and the violated rule):
x / dz2 must be a CUDA bf16 4-D channels_last tensor whose shape passes in_scope on a device of the package's
capability; w must be bf16 [C, 32, 3, 3] on x's device (the caller rounds the effective weight to bf16 ONCE: no
cast here); alpha must be a finite number in [0, 1] (the kernels' fmaxf(v, alpha * v) lrelu identity); the slope
source (a1 / src) must be bf16 channels_last of x's shape on x's device.  The binding repeats the geometry and
layout checks natively; nothing is cast, copied, padded or re-laid-out on the way to the kernel.

Slope convention: slope = alpha where the bf16 source's SIGN BIT is set (so -0 -> alpha: the
faithful slope of a negative pre-activation that underflowed through alpha * y), else 1.

Caches (the sm100 pattern): the weight packs keyed on a tensor (+ version) or on a key object
(+ its parameter signature; ``key`` is the block's ``(operands.L2Key, config)``) also record
tensor.cache_stamp(key) and miss when the global epoch or the key's epoch moved (tensor.invalidate);
invalidate_caches() here bumps those epochs and drops the entries.  Every cached tensor carries a
tensor.StreamReady record so a hit from another stream orders after the producing stream and pins the storage.
The caches belong to ONE GroupedConv instance (one target) and hold tensors of the operands' device.
"""
from __future__ import annotations

import weakref

import torch
from torch.utils.weak import WeakTensorKeyDictionary as _WeakTensorKeyDictionary

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.sm89 import TARGET
from R3GAN2.kernels.sm89 import build as _build
from R3GAN2.kernels.sm89.target import Target
from R3GAN2.kernels.tensor import (
    StreamReady as _StreamReady, cache_stamp as _stamp, invalidate as _invalidate_epoch,
    module_slots as _module_slot_table, pack_gconv as _pack_gconv, pack_gconv_dgrad as _pack_gconv_dgrad,
    tensor_version as _tensor_version,
)

__all__ = ["GroupedConv", "ext", "warm", "in_scope", "gconv_config", "gconv32_act", "gconv32_dgrad_slope",
           "gconv32_conv_slope", "invalidate_caches", "scope_violation", "RULE", "CONFIGS_USED", "ROUTES"]

_INT32_MAX = 2 ** 31 - 1
_TILE_ROWS, _TILE_COLS = 16, 8       # TH x TW of gconv_kernel.cu (the generic path)
ROUTES = ("act", "slope")


# ------------------------------------------------------------------------------------------------ admissibility
def scope_violation(N: int, C: int, H: int, W: int):
    """None when [N, C, H, W] is admissible, else the violated rule (pure arithmetic; no extension, no device)."""
    if N < 1 or C < 1 or H < 1 or W < 1:
        return "every extent must be >= 1"
    if max(N, C, H, W) > _INT32_MAX:
        return "every extent must fit int32 (kernel arguments)"
    if C % 128:
        return "C % 128 == 0 required (the binding's slab rule: 4 x 32 channels)"
    if H == 8 and W == 8:
        if N % 2:
            return "N must be even at 8x8 (the image-pair path interleaves two images per tile)"
    elif H % _TILE_ROWS or W % _TILE_COLS:
        return ("H == W == 8 (the image-pair path) or H % 16 == 0 and W % 8 == 0 (the 16x8-tile path) required; no "
                "kernel serves this geometry")
    if (16 * W + 9) * C > _INT32_MAX:
        return "(16 * W + 9) * C <= 2^31 - 1 required (the loader's int32 per-chunk offsets from the tile origin)"
    return None


def in_scope(N: int, C: int, H: int, W: int) -> bool:
    """The general admissibility rule of the sm8x grouped conv (module docstring).  Pure arithmetic."""
    N, C, H, W = int(N), int(C), int(H), int(W)
    return scope_violation(N, C, H, W) is None


def _check_alpha(alpha, what: str) -> float:
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise UnsupportedOperation(f"{what}: alpha must be a number in [0, 1], got {alpha!r}") from None
    if not (0.0 <= a <= 1.0):          # a NaN fails both comparisons
        raise UnsupportedOperation(f"{what}: alpha must be in [0, 1], got {a}")
    return a


# ------------------------------------------------------------------------------------------------ the sm89 rule
def _rule_sm89(route: str, N: int, C: int, H: int, W: int) -> str:
    """The L40S rule (module docstring): by path and batch band."""
    if H == 8 and W == 8:                                   # the image-pair path
        if N <= 512:
            return "gc_g1w4_s2" if route == "act" else "gc_g2w8_s2"
        return "gc_g2w8_s2"
    return "gc_g1w4_s3" if N <= 512 else "gc_g2w8_s2"       # the 16x8-tile path


RULE = _rule_sm89
CONFIGS_USED = ("gc_g1w4_s2", "gc_g1w4_s3", "gc_g2w8_s2")    # every configuration RULE can return (load-time check)


# ------------------------------------------------------------------------------------------------ the surface
class GroupedConv:
    """The grouped-conv surface of one sm8x target: ``rule(route, N, C, H, W) -> configuration name`` over the
    in_scope domain, ``configs_used`` = every name the rule can return (verified against the extension and the
    target's smem limit at load).  Instances own their weight-pack caches."""

    def __init__(self, target: Target, rule, configs_used: tuple, what: str):
        self.target = target
        self.rule = rule
        self.configs_used = tuple(configs_used)
        self.what = what
        self._ext = None
        self._index: dict = {}
        self._names: list = []
        self._route_memo: dict = {}           # (route, N, C, H, W) -> configuration index
        self._pack_cache = _WeakTensorKeyDictionary()      # weak keys: id()-reuse of collected tensors aliased a plain id-dict
        self._dgrad_cache = _WeakTensorKeyDictionary()
        self._module_packs = weakref.WeakKeyDictionary()   # key object -> [sig, fwd_pack, dgrad_pack]; entries die with the key
        self._module_slots = weakref.WeakKeyDictionary()   # module -> its parameter / buffer SLOT table

    # -- extension ---------------------------------------------------------------------------------------------
    def ext(self):
        """The extension handle (builds / imports on first use; the rule's configurations are verified once:
        present in the binary and within the target's per-block shared-memory limit)."""
        if self._ext is None:
            ext = _build.gconv_extension(self.target)
            names = list(ext.names())
            if set(names) != set(self.configs_used) or len(names) != len(self.configs_used):
                raise RuntimeError(f"{self.what}: production exports {names} != reachable {self.configs_used}")
            index = {n: i for i, n in enumerate(names)}
            for name in self.configs_used:
                if name not in index:
                    raise RuntimeError(f"{self.what}: the selection rule names {name}, which the gconv_sm{self.target.ext_arch} "
                                       f"extension does not define ({names})")
                smem = int(ext.smem(index[name]))
                if smem > self.target.smem_block_bytes:
                    raise RuntimeError(f"{self.what}: the selection rule names {name} ({smem} B of shared storage), which "
                                       f"exceeds the target's per-block limit of {self.target.smem_block_bytes} B (resource rule)")
            self._index = index
            self._names = names
            self._ext = ext
        return self._ext

    def warm(self, device=None) -> None:
        """Build (or load from the cache) the extension now.  ``device`` None = the current CUDA device when one
        exists (a GPU-less prebuild only loads the binary); a device of another capability raises."""
        self.ext()
        if device is None:
            if not torch.cuda.is_available():
                return
            device = torch.device("cuda", torch.cuda.current_device())
        device = torch.device(device)
        if device.type != "cuda":
            raise UnsupportedOperation(f"{self.what}: warm needs a CUDA device, got {device}")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        _build.check_device(self.target, device, f"{self.what}.warm")

    # -- selection -----------------------------------------------------------------------------------------------
    def in_scope(self, N: int, C: int, H: int, W: int) -> bool:
        return in_scope(N, C, H, W)

    def gconv_config(self, route: str, N: int, C: int, H: int, W: int) -> str:
        """The designated configuration of ``route`` ("act" / "slope") at [N, C, H, W]: the rule, verified against
        the extension's own can() (a disagreement raises; no other configuration is tried).  Raises
        UnsupportedOperation outside in_scope, naming the rule."""
        return self._names[self._config_index(route, int(N), int(C), int(H), int(W))]

    def _config_index(self, route: str, N: int, C: int, H: int, W: int) -> int:
        if route not in ROUTES:
            raise UnsupportedOperation(f"{self.what}: unknown route {route!r} (act / slope)")
        key = (route, N, C, H, W)
        hit = self._route_memo.get(key)
        if hit is not None:
            return hit
        why = scope_violation(N, C, H, W)
        if why is not None:
            raise UnsupportedOperation(f"{self.what}: shape [N={N}, C={C}, {H}x{W}] is outside the kernels' geometry: {why}")
        name = self.rule(route, N, C, H, W)
        ext = self.ext()
        i = self._index.get(name)
        if i is None or name not in self.configs_used:
            raise RuntimeError(f"{self.what}: the selection rule returned {name!r} for {key}, which is not one of its "
                               f"declared configurations {self.configs_used}")
        if not bool(ext.can(i, N, C, H, W)):
            raise UnsupportedOperation(f"{self.what}: shape [N={N}, C={C}, {H}x{W}] is rejected by the extension's "
                                       f"{name}.can() (its geometry / resource rule disagrees with this module's; no "
                                       f"other configuration is tried)")
        self._route_memo[key] = i
        return i

    # -- operand checks ------------------------------------------------------------------------------------------
    def _check_activation(self, t, name: str) -> tuple:
        if not isinstance(t, torch.Tensor) or not t.is_cuda:
            raise UnsupportedOperation(f"{self.what}: {name} must be a CUDA tensor, got {type(t).__name__}"
                                       f"{'' if not isinstance(t, torch.Tensor) else ' on ' + str(t.device)}")
        if t.dtype is not torch.bfloat16:
            raise UnsupportedOperation(f"{self.what}: {name} must be bf16, got {t.dtype}")
        if t.dim() != 4 or not t.is_contiguous(memory_format=torch.channels_last):
            raise UnsupportedOperation(f"{self.what}: {name} must be a 4-D channels_last (NHWC) tensor, got shape "
                                       f"{tuple(t.shape)} strides {tuple(t.stride())}")
        N, C, H, W = (int(v) for v in t.shape)
        why = scope_violation(N, C, H, W)
        if why is not None:
            raise UnsupportedOperation(f"{self.what}: {name} [N={N}, C={C}, {H}x{W}] is outside the kernels' geometry: {why}")
        _build.check_device(self.target, t.device, self.what)
        return N, C, H, W

    def _check_weight(self, w, x, C: int, name: str = "w") -> None:
        if not isinstance(w, torch.Tensor) or not w.is_cuda or w.device != x.device:
            raise UnsupportedOperation(f"{self.what}: {name} must be a CUDA tensor on {x.device}, got "
                                       f"{type(w).__name__}{'' if not isinstance(w, torch.Tensor) else ' on ' + str(w.device)}")
        if w.dtype is not torch.bfloat16:
            raise UnsupportedOperation(f"{self.what}: {name} must be bf16 (rounded ONCE by the caller), got {w.dtype}")
        if tuple(w.shape) != (C, 32, 3, 3):
            raise UnsupportedOperation(f"{self.what}: {name} must be [C, 32, 3, 3] = [{C}, 32, 3, 3], got {tuple(w.shape)}")

    def _check_slope_source(self, src, x, name: str) -> None:
        if not isinstance(src, torch.Tensor) or not src.is_cuda or src.device != x.device:
            raise UnsupportedOperation(f"{self.what}: {name} must be a CUDA tensor on {x.device}, got "
                                       f"{type(src).__name__}{'' if not isinstance(src, torch.Tensor) else ' on ' + str(src.device)}")
        if src.dtype is not torch.bfloat16:
            raise UnsupportedOperation(f"{self.what}: {name} must be bf16, got {src.dtype}")
        if tuple(src.shape) != tuple(x.shape) or not src.is_contiguous(memory_format=torch.channels_last):
            raise UnsupportedOperation(f"{self.what}: {name} must be channels_last of the operand's shape {tuple(x.shape)}, "
                                       f"got shape {tuple(src.shape)} strides {tuple(src.stride())}")

    # -- weight packs (the sm100 pattern) --------------------------------------------------------------------------
    def _pack(self, w: torch.Tensor) -> torch.Tensor:
        """[C, 32, 3, 3] bf16 -> [C, 288] (k = ci + 32*kx + 96*ky); cached on (tensor, version, epoch)."""
        ver = _tensor_version(w)                     # None: an inference tensor, never cached
        hit = self._pack_cache.get(w) if ver is not None else None
        if hit is not None and hit[0] == ver and hit[3] == _stamp(w):      # version AND invalidation epoch
            hit[2].use(hit[1])
            return hit[1]
        packed = _pack_gconv(w)
        if ver is not None:
            self._pack_cache[w] = (ver, packed, _StreamReady(w.device), _stamp(w))
        return packed

    def _pack_dgrad(self, w: torch.Tensor) -> torch.Tensor:
        """The transposed-convolution pack: convT(., w) == conv(., w') with w'[g][a, b, ky, kx] = w[g][b, a, 2-ky,
        2-kx] (co <-> ci transpose + spatial flip); the same kernel binary, a different pack."""
        ver = _tensor_version(w)
        hit = self._dgrad_cache.get(w) if ver is not None else None
        if hit is not None and hit[0] == ver and hit[3] == _stamp(w):
            hit[2].use(hit[1])
            return hit[1]
        packed = _pack_gconv_dgrad(w)
        if ver is not None:
            self._dgrad_cache[w] = (ver, packed, _StreamReady(w.device), _stamp(w))
        return packed

    def _module_sig(self, m):
        """The change detector of a key object: (version, data_ptr) of every tensor it exposes (in-place updates
        bump the version, .data reassignment changes the pointer, a replaced Parameter is read fresh from its
        slot); None when any tensor is an inference tensor (no version counter: never cached)."""
        if not isinstance(m, torch.nn.Module):
            ts = list(m.parameters()) + list(m.buffers())
        else:
            ts = [p for p in (d.get(n) for d, n in _module_slot_table(m, self._module_slots)[3]) if p is not None]
        sig = []
        for p in ts:
            v = _tensor_version(p)
            if v is None:
                return None
            sig.append((v, p.data_ptr()))
        return tuple(sig)

    def _pack_keyed(self, w: torch.Tensor, key, dgrad: bool) -> torch.Tensor:
        """Pack with an optional stable cache key: the derived (normalized, gain-folded) weight is a FRESH tensor
        every call, so the identity-keyed cache misses every production call; keying on the block's key object +
        its parameter version signature makes repeated calls within a step hit and invalidates exactly on weight
        updates.  ``key``: the key object (parameters() / buffers()), ``(key, config)`` with the plain values the
        derived weight depends on besides the key's tensors, or None (tensor-keyed cache only).  CONTRACT: same
        key tensor versions (+ w shape / dtype + config) => same derived weight."""
        module, cfg = key if isinstance(key, tuple) else (key, None)
        if module is None:
            return self._pack_dgrad(w) if dgrad else self._pack(w)
        msig = self._module_sig(module)
        if msig is None or w.is_inference():          # inference tensors: no version counters to key on
            return self._pack_dgrad(w) if dgrad else self._pack(w)
        sig = msig + (tuple(w.shape), w.dtype, cfg, _stamp(module))     # + the invalidation epoch of the key
        ent = self._module_packs.get(module)
        if ent is None or ent[0] != sig:
            ent = [sig, None, None]
            self._module_packs[module] = ent
        i = 2 if dgrad else 1
        if ent[i] is None:
            ent[i] = ((self._pack_dgrad(w) if dgrad else self._pack(w)), _StreamReady(w.device))
        ent[i][1].use(ent[i][0])            # a hit from another stream waits for the pack and pins its storage
        return ent[i][0]

    def invalidate_caches(self, key=None) -> None:
        """Invalidate the weight-pack caches of one key object (or of everything when None): bumps the
        invalidation epoch of the key (tensor.invalidate -- the global epoch for None), which every pack entry
        compares on a hit, and drops the entries this key holds.  Needed after a write that bypasses the version
        counter (``.data`` in place) or a STRUCTURAL change to a keyed module; parameter / submodule replacement
        and ordinary in-place updates are detected by the signature itself.  No extension is loaded here."""
        _invalidate_epoch(key)
        if isinstance(key, tuple):
            key = key[0]
        if key is None:
            self._module_packs.clear()
            self._module_slots.clear()
            self._pack_cache.clear()
            self._dgrad_cache.clear()
            return
        self._module_packs.pop(key, None)
        self._module_slots.pop(key, None)
        ts = (list(key.parameters()) if hasattr(key, "parameters") else []) + (list(key.buffers()) if hasattr(key, "buffers") else [])
        for p in ts:                                                            # tensor-keyed packs of its parameters AND buffers
            self._pack_cache.pop(p, None)
            self._dgrad_cache.pop(p, None)

    # -- the three ops -----------------------------------------------------------------------------------------------
    def gconv32_act(self, x: torch.Tensor, w: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
        """a2 = lrelu(conv3x3(x, w), alpha): the block's L2 stage with the activation gain already folded into w.
        x bf16 channels_last [N, C, H, W] (in_scope), w bf16 [C, 32, 3, 3] (the effective L2 weight rounded once),
        alpha in [0, 1], key = the pack-cache key or None.  Returns bf16 channels_last, one rounding after the
        fp32 lrelu.  Raises UnsupportedOperation before any launch on any inadmissible operand."""
        N, C, H, W = self._check_activation(x, "x")
        self._check_weight(w, x, C)
        a = _check_alpha(alpha, self.what)
        i = self._config_index("act", N, C, H, W)
        wpk = self._pack_keyed(w, key, False)
        out = torch.empty_like(x)
        self.ext().run_act(i, x, wpk, out, a)
        return out

    def gconv32_dgrad_slope(self, dz2: torch.Tensor, w: torch.Tensor, a1: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
        """dz1 = convT(dz2, w) * slope(a1), one kernel (the L2 backward of the block).  dz2 = the gradient wrt the
        L2 pre-activation (bf16 channels_last, in_scope), w = the RAW-ORDER effective L2 weight bf16 [C, 32, 3, 3]
        (the dgrad transform + pack happen here, cached), a1 = the block's post-activation-1 tensor (bf16
        channels_last, dz2's shape).  slope from a1's SIGN BIT: alpha at -0, 1 at +0.
        Raises UnsupportedOperation before any launch on any inadmissible operand."""
        N, C, H, W = self._check_activation(dz2, "dz2")
        self._check_weight(w, dz2, C)
        self._check_slope_source(a1, dz2, "a1")
        a = _check_alpha(alpha, self.what)
        i = self._config_index("slope", N, C, H, W)
        wpk = self._pack_keyed(w, key, True)
        out = torch.empty_like(dz2)
        self.ext().run_slope(i, dz2, wpk, out, a1, a)
        return out

    def gconv32_conv_slope(self, x: torch.Tensor, w: torch.Tensor, src: torch.Tensor, alpha: float = 0.2, key=None) -> torch.Tensor:
        """q = conv3x3(x, w) * slope(src), one kernel: the slope epilogue with the FORWARD pack (the explicit VJP's
        q step, q = conv(p, w2) * slope(y2)).  Operands as gconv32_dgrad_slope (src takes a1's role).  Raises
        UnsupportedOperation before any launch on any inadmissible operand."""
        N, C, H, W = self._check_activation(x, "x")
        self._check_weight(w, x, C)
        self._check_slope_source(src, x, "src")
        a = _check_alpha(alpha, self.what)
        i = self._config_index("slope", N, C, H, W)
        wpk = self._pack_keyed(w, key, False)
        out = torch.empty_like(x)
        self.ext().run_slope(i, x, wpk, out, src, a)
        return out


# ------------------------------------------------------------------------------------------------ the sm89 instance
SURFACE = GroupedConv(TARGET, RULE, CONFIGS_USED, "sm89.gconv32")
ext = SURFACE.ext
warm = SURFACE.warm
gconv_config = SURFACE.gconv_config
gconv32_act = SURFACE.gconv32_act
gconv32_dgrad_slope = SURFACE.gconv32_dgrad_slope
gconv32_conv_slope = SURFACE.gconv32_conv_slope
invalidate_caches = SURFACE.invalidate_caches
