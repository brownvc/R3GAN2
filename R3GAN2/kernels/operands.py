# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Operand derivation of the fused feed-forward block: the raw parameters -> the kernels' operands.

ONE derivation, the operand pack (``ops/blockops``): one launch writes every kernel operand of a block (w1k / b1 /
s1 / w2k / w3k, bf16 weights + fp32 bias / noise scale) from the three raw fp32 weights and the two gains, for
any row width (the pack keeps a row in registers up to its register capacity and takes its generic row path
beyond, both the normweight kernel's own mathematics).  Two ways to obtain the operands, same launch, same values:

* trainable block: the raw Function (ffn_functions._FusedFFN) runs the pack inside its forward and the pack
  backward inside its backward, so the fp32 weight and gain cotangents never pass through a bf16 slot;
* frozen block (nothing in the derivation requires grad and the caller handed a ``cache_key`` in): the operands
  of the SAME pack launch are kept across calls (``frozen_operands``), keyed on the caller's key, the raw weights'
  identity / version, the gains' geometry and the block configuration -- so a cache hit and a cache miss run
  identical mathematics.

Backend-side caches (the grouped-conv weight packs) are keyed on ``l2_key(params)``: a package-owned key object
that stands for the block's W2 tensor (one per tensor, dies with it) and exposes the ``parameters()`` protocol
those caches sign their entries with.  No model class, method or attribute is read anywhere in this module.
"""
from __future__ import annotations

import math
import weakref
from typing import Any, Dict, Optional, Tuple

import torch

from R3GAN2.kernels.errors import UnsupportedOperation
from R3GAN2.kernels.ops import blockops as _bo
from R3GAN2.kernels.tensor import StreamReady as _StreamReady, tensor_version as _tensor_version


# ================================================================================================= tensor-keyed maps
class TensorKeyed:
    """A map keyed on a tensor's IDENTITY whose entries die with the tensor.  (``weakref.WeakKeyDictionary`` cannot
    key on tensors: its lookups compare weak references through ``Tensor.__eq__``, an elementwise op.)  A recycled
    id() can never alias a new tensor to an old entry: the entry keeps a weak reference and ``get`` checks it."""
    __slots__ = ("_d",)

    def __init__(self):
        self._d: Dict[int, tuple] = {}

    def get(self, t, default=None):
        e = self._d.get(id(t))
        if e is None or e[0]() is not t:
            return default
        return e[1]

    def set(self, t, value) -> None:
        d, i = self._d, id(t)

        def _gone(r, d=d, i=i):
            e = d.get(i)
            if e is not None and e[0] is r:
                del d[i]
        d[i] = (weakref.ref(t, _gone), value)

    def pop(self, t, default=None):
        e = self._d.get(id(t))
        if e is None or e[0]() is not t:
            return default
        del self._d[id(t)]
        return e[1]

    def clear(self) -> None:
        self._d.clear()

    def __contains__(self, t) -> bool:
        e = self._d.get(id(t))
        return e is not None and e[0]() is t

    def __len__(self) -> int:
        return len(self._d)


# ================================================================================================= block description
def block_cin(params) -> int:
    """The block's input channel count from the raw L1 weight ([H, Cin + 1 (+1 noise), 1, 1])."""
    return int(params.W1.shape[1]) - (2 if params.noise else 1)


def config(params) -> tuple:
    """The plain-value configuration the derived operands depend on besides the raw tensors (part of every cache
    key, so a changed slope / gain / centering / group count / noise flag re-derives)."""
    c1, c2, c3 = params.centered
    return (float(params.alpha), float(params.act_gain), int(params.groups), bool(c1), bool(c2), bool(c3),
            bool(params.noise))


def scales(params) -> Tuple[float, float, float]:
    """(1/sqrt(K1), act_gain/sqrt(K2), 1/sqrt(K3)): the per-layer normalization scales of the effective weights."""
    k1, k2, k3 = params.W1[0].numel(), params.W2[0].numel(), params.W3[0].numel()
    return (1.0 / math.sqrt(k1), float(params.act_gain) / math.sqrt(k2), 1.0 / math.sqrt(k3))


# ================================================================================================= the L2 cache key
class L2Key:
    """The key object the backend's weight-pack cache hangs a block's derived L2 operands on: one per W2 tensor
    (``l2_key``), weak-referenceable, dies with the tensor.  It exposes the ``parameters()`` / ``buffers()``
    protocol that cache signs its entries with (the tensor's (version, data_ptr) pair: in-place updates and
    ``.data`` reassignment are seen; CONTRACTS section 6)."""
    __slots__ = ("_ref", "__weakref__")

    def __init__(self, w2: torch.Tensor):
        self._ref = weakref.ref(w2)

    def parameters(self):
        t = self._ref()
        return () if t is None else (t,)

    def buffers(self):
        return ()

    def __repr__(self):
        t = self._ref()
        return f"L2Key({'dead' if t is None else tuple(t.shape)})"


_L2_KEYS = TensorKeyed()        # W2 tensor -> L2Key


def l2_key(params) -> tuple:
    """(L2Key of params.W2, config(params)): what the L2 ops receive as their cache key.  The configuration part
    makes a gain / centering change re-pack even though the tensor's version is unchanged."""
    W2 = params.W2
    key = _L2_KEYS.get(W2)
    if key is None:
        key = L2Key(W2)
        _L2_KEYS.set(W2, key)
    return (key, config(params))


# ================================================================================================= the operand pack
_PACK_META = TensorKeyed()      # W2 tensor -> (key, meta): the per-block constants of the pack (NO tensors)


def pack_meta(params) -> dict:
    """The constants of a block for ops/blockops.pack_fwd / pack_bwd (cin, flags, scales, shapes), derived from the
    FFNParams and cached per W2 tensor.  Only plain values are cached (the raw-weight views are re-created per
    call, because a cached view freezes the parameter's requires_grad flag of the moment it was made).  A block
    whose rows exceed the pack's capacity is refused here (api.require_supported_training_case refuses it earlier
    for a declared contract; this is the internal guard)."""
    W1, W2, W3 = params.W1, params.W2, params.W3
    cfg = config(params)
    key = (tuple(W1.shape), tuple(W2.shape), tuple(W3.shape), W1.device.index, cfg)
    hit = _PACK_META.get(W2)
    if hit is not None and hit[0] == key:
        return hit[1]
    if not (W1.is_cuda and W2.is_cuda and W3.is_cuda and W1.dtype is torch.float32 and W2.dtype is torch.float32
            and W3.dtype is torch.float32 and W1.dim() == 4 and W2.dim() == 4 and W3.dim() == 4):
        raise UnsupportedOperation("ffn: the raw weights must be 4-D fp32 CUDA tensors")
    c1, c2, c3 = params.centered
    meta = dict(cin=block_cin(params), has_noise=bool(params.noise), centered=(int(c1), int(c2), int(c3)),
                scales=scales(params), gain2=float(params.act_gain), w2_shape=tuple(W2.shape), r3=int(W3.shape[0]),
                alpha=float(params.alpha), groups=int(params.groups))
    _PACK_META.set(W2, (key, meta))
    return meta


def block_meta(params, input_gain: torch.Tensor, residual_gain: torch.Tensor):
    """The pack's description of a block: (W1f, W2f, W3f, ig, rg, meta) with the raw weights as contiguous 2-D
    views, the gains flat fp32 [cin] / [r3] (a 1-element gain is expand()ed: autograd's expand backward sums the
    per-channel gradient) and meta = pack_meta(params).  Raises UnsupportedOperation for a non-contiguous raw
    weight or a gain of the wrong size / dtype."""
    from R3GAN2.kernels.contract import validate_ffn_parameters
    validate_ffn_parameters(params, input_gain, residual_gain)
    meta = pack_meta(params)
    W1, W2, W3 = params.W1, params.W2, params.W3
    W1f, W2f, W3f = W1.view(W1.shape[0], -1), W2.view(W2.shape[0], -1), W3.view(W3.shape[0], -1)
    cin, r3 = meta["cin"], meta["r3"]
    if input_gain.dtype is not torch.float32 or residual_gain.dtype is not torch.float32:
        raise UnsupportedOperation(f"ffn: the gains must be fp32, got {input_gain.dtype} / {residual_gain.dtype}")
    if not (input_gain.is_cuda and residual_gain.is_cuda and input_gain.device == W1.device
            and residual_gain.device == W1.device):
        raise UnsupportedOperation("ffn: the gains must live on the raw weights' device")
    ig = input_gain.view(-1)
    rg = residual_gain.view(-1)
    if ig.numel() == 1 and cin != 1:
        ig = ig.expand(cin).contiguous()
    if rg.numel() == 1 and r3 != 1:
        rg = rg.expand(r3).contiguous()
    if ig.numel() != cin or rg.numel() != r3:
        raise UnsupportedOperation(f"ffn: input_gain must have {cin} elements and residual_gain {r3}, got "
                                   f"{input_gain.numel()} / {residual_gain.numel()}")
    return W1f, W2f, W3f, ig, rg, meta


def pack_kwargs(meta: dict) -> dict:
    """The keyword arguments ops/blockops.pack_fwd / pack_bwd take from a block's meta."""
    return dict(cin=meta["cin"], has_noise=meta["has_noise"], centered=meta["centered"], scales=meta["scales"],
                gain2=meta["gain2"])


# ================================================================================================= the frozen cache
_EFF_CACHE = TensorKeyed()      # W2 tensor -> (key, payload, StreamReady): the frozen block's kernel operands


def frozen_key(params, input_gain: torch.Tensor, residual_gain: torch.Tensor, cache_key):
    """The frozen-operand cache key when NOTHING in the derivation requires grad and the caller handed a
    ``cache_key`` in: the caller's key (its contract: it changes whenever the inputs the gains derive from
    change), the raw weights' identity / version, the gains' geometry and the block configuration.  None when the
    cache is off (cache_key None), when any raw weight or gain requires grad under grad mode (autograd must see a
    fresh derivation) or is an inference tensor (no version counter to key on) -- so the cache is bitwise-safe by
    construction: it only ever returns operands the same pack launch would have written again."""
    if cache_key is None:
        return None
    grad = torch.is_grad_enabled()
    key = [cache_key]
    for t in (params.W1, params.W2, params.W3):
        if t.is_inference() or (grad and t.requires_grad):
            return None
        key.append(t.data_ptr()); key.append(t._version)
    for g in (input_gain, residual_gain):
        if g.is_inference() or (grad and g.requires_grad):
            return None
        # the gains are temporaries derived from the application's alpha parameters: their VALUE identity is the
        # caller's cache_key (the alphas' (data_ptr, _version)); their geometry and dtype are keyed here too
        key.append(tuple(g.shape)); key.append(g.dtype)
    key.append(config(params))
    return tuple(key)


def frozen_operands(params, input_gain: torch.Tensor, residual_gain: torch.Tensor, key: tuple):
    """(w1k, b1, s1, w2k [C, 32, 3, 3], w3k) of a frozen block from the cache, or from ONE pack launch (no
    autograd) that is then cached under ``key``."""
    hit = _EFF_CACHE.get(params.W2)
    if hit is not None and hit[0] == key:
        hit[2].use(*hit[1])           # built on another stream: order after it and pin the storage
        return hit[1]
    W1f, W2f, W3f, ig, rg, meta = block_meta(params, input_gain, residual_gain)
    with torch.no_grad():
        w1k, b1, s1, w2k, w3k, _stats = _bo.pack_fwd(W1f.detach(), W2f.detach(), W3f.detach(), ig.detach(),
                                                     rg.detach(), **pack_kwargs(meta))
    out = (w1k, b1, s1, w2k.view(meta["w2_shape"]), w3k)
    _EFF_CACHE.set(params.W2, (key, out, _StreamReady(W1f.device)))
    return out


# ================================================================================================= invalidation
def invalidate_caches(params=None) -> None:
    """Drop this module's derived-operand caches: the frozen operands and the pack constants of one block
    (``params``: keyed on its W2 tensor) or of every block (None).  The backend-side caches keyed on
    ``l2_key(params)`` are dropped by ffn.invalidate_caches, which calls this first."""
    if params is None:
        _EFF_CACHE.clear()
        _PACK_META.clear()
    else:
        _EFF_CACHE.pop(params.W2, None)
        _PACK_META.pop(params.W2, None)
