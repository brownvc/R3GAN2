# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Backend-neutral tensor utilities: grouped-convolution packing, the module slot tables, the stream-publication
record of cached tensors, and the INVALIDATION EPOCH every module- / tensor-keyed cache of the package checks.
The grouped-conv surfaces have no fp32 fallback convolution (no fallback route exists).

Invalidation epoch.  Backend caches (grouped-conv weight packs, the pair provider's acp images, the operand pack's
position tables and block constants) are keyed on a tensor or a key object plus its version signature; a write
that bypasses the version counter (``.data`` in place) or a structural change is invisible to those keys, and the
caches live in module singletons that outlive the kernel bundles (``ffn_bundle.reset_kernels()`` drops the bundles,
not the caches), so an invalidation that walks the live bundles cannot reach them.  Instead every such cache records
``cache_stamp(key)`` = (global epoch, per-key epoch) when it fills and misses when either changed:
``invalidate()`` bumps the global epoch (every cache of the process misses once), ``invalidate(key)`` bumps the epoch
of one key object (a block's L2 key, a module, a tensor) and of the tensors it exposes through ``parameters()`` /
``buffers()``.  No registry walk, no extension load, no reference to any backend: a bundle rebuilt after a reset can
never recover a stale transformed weight.
"""
from __future__ import annotations

import weakref


def pack_gconv(w):
    """[C, 32, 3, 3] -> [C, 288], k = ci + 32*kx + 96*ky."""
    C = w.shape[0]
    assert w.shape[1:] == (32, 3, 3), f"bad weight shape {tuple(w.shape)}"
    return w.permute(0, 2, 3, 1).reshape(C, 288).contiguous()


def pack_gconv_dgrad(w):
    """dgrad pack: W'[g][a,b,ky,kx] = W[g][b,a,2-ky,2-kx], then pack_gconv.
    Valid because stride-1/pad-1/3x3 dgrad geometry == fprop geometry."""
    C = w.shape[0]
    assert w.shape[1:] == (32, 3, 3), f"bad weight shape {tuple(w.shape)}"
    wt = (w.view(C // 32, 32, 32, 3, 3)
            .transpose(1, 2).flip(3, 4).reshape(C, 32, 3, 3))
    return pack_gconv(wt)


def unpack_gconv_wgrad(dw):
    """fp32 [C, 288] (pack k-order) -> [C, 32, 3, 3]."""
    C = dw.shape[0]
    return dw.view(C, 3, 3, 32).permute(0, 3, 1, 2)


# ---------------------------------------------------------------------------------------------- weak id-keyed map
class WeakKeyed:
    """A map keyed on an object's IDENTITY whose entries die with the object: tensors (``weakref.WeakKeyDictionary``
    cannot key on them -- its lookups compare weak references through ``Tensor.__eq__``, an elementwise op), modules,
    key objects.  A recycled id() can never alias a new object to an old entry: the entry keeps a weak reference and
    every lookup checks it.  Objects that cannot be weakly referenced are not stored (``set`` returns False)."""
    __slots__ = ("_d",)

    def __init__(self):
        self._d = {}

    def get(self, k, default=None):
        e = self._d.get(id(k))
        if e is None or e[0]() is not k:
            return default
        return e[1]

    def set(self, k, value) -> bool:
        d, i = self._d, id(k)

        def _gone(r, d=d, i=i):
            e = d.get(i)
            if e is not None and e[0] is r:
                del d[i]
        try:
            d[i] = (weakref.ref(k, _gone), value)
        except TypeError:                       # not weakly referenceable: never stored
            return False
        return True

    def pop(self, k, default=None):
        e = self._d.get(id(k))
        if e is None or e[0]() is not k:
            return default
        del self._d[id(k)]
        return e[1]

    def clear(self) -> None:
        self._d.clear()

    def __contains__(self, k) -> bool:
        e = self._d.get(id(k))
        return e is not None and e[0]() is k

    def __len__(self) -> int:
        return len(self._d)


# ---------------------------------------------------------------------------------------------- invalidation epoch
_EPOCH = 0                      # the global epoch: bumped by invalidate()
_KEY_EPOCH = WeakKeyed()        # key object -> its own epoch (0 until invalidate(key) bumps it)


def cache_epoch() -> int:
    """The global invalidation epoch (bumped by ``invalidate()``)."""
    return _EPOCH


def _key_object(m):
    """The object a cache keys on: a ``(module, config)`` key tuple (ffn_operands.l2_key) means its module."""
    return m[0] if isinstance(m, tuple) and m else m


def module_epoch(m) -> int:
    """The epoch of one key object (a block's L2 key, a module, a tensor; a ``(module, config)`` tuple means the
    module): 0 until ``invalidate(m)`` bumped it.  An object that cannot be weakly referenced has epoch 0 forever
    (nothing is ever cached under it: every cache below stores weak references)."""
    m = _key_object(m)
    if m is None:
        return 0
    return _KEY_EPOCH.get(m, 0)


def cache_stamp(m=None) -> tuple:
    """(global epoch, epoch of ``m``): what a cache entry records when it fills and compares on every hit."""
    return (_EPOCH, module_epoch(m))


def _exposed_tensors(m):
    """The tensors a key object exposes through the ``parameters()`` / ``buffers()`` protocol (nn.Module,
    ffn_operands.L2Key, test stand-ins); nothing for a bare tensor or an object without the protocol."""
    out = []
    for name in ("parameters", "buffers"):
        fn = getattr(m, name, None)
        if callable(fn):
            try:
                out.extend(t for t in fn() if t is not None)
            except TypeError:
                pass
    return out


def invalidate(m=None) -> int:
    """Bump the invalidation epoch: of every cache of the process (``m`` None) or of the key object ``m`` -- and of
    every tensor it exposes through ``parameters()`` / ``buffers()``, so tensor-keyed packs of its parameters miss
    too.  Returns the new epoch of the bumped key (the global one for None).  Reaches every module- / tensor-keyed
    cache of every backend without naming one: they compare ``cache_stamp(key)`` on each hit."""
    global _EPOCH
    if m is None:
        _EPOCH += 1
        return _EPOCH
    m = _key_object(m)
    new = _KEY_EPOCH.get(m, 0) + 1
    if not _KEY_EPOCH.set(m, new):
        return 0                                # not weakly referenceable: nothing can be cached under it
    for t in _exposed_tensors(m):
        if t is not m:
            _KEY_EPOCH.set(t, _KEY_EPOCH.get(t, 0) + 1)
    return new


def module_tree_ids(m) -> tuple:
    """id() of every submodule of ``m`` at every depth (registration order): the identity of the module tree."""
    ids = []
    stack = [m]
    while stack:
        cur = stack.pop()
        for c in cur._modules.values():
            ids.append(id(c))
            if c is not None:
                stack.append(c)
    return tuple(ids)


def _module_tree(m) -> tuple:
    mods = []
    stack = [m]
    while stack:
        cur = stack.pop()
        for c in cur._modules.values():
            mods.append(c)
            if c is not None:
                stack.append(c)
    return tuple(mods)


def module_slots(m, cache, extra=None) -> tuple:
    """The parameter / buffer SLOTS of a module tree, cached per module in ``cache`` (a WeakKeyDictionary keyed
    by ``m``): ``(pslots, bslots, tree_ids, flat, submodules, extra_value)`` with pslots = ((owner._parameters,
    name), ...), bslots = ((owner._buffers, name), ...), flat = pslots + bslots and extra_value = ``extra(m)``
    evaluated when the table is (re)built (a per-tree derived fact the caller wants for free on the hot path;
    every caller sharing a cache must pass the same ``extra``).  nn.Module.parameters() re-walks the tree
    on every call (~40 us for an FFN block); a cache key reads the CURRENT tensor out of each slot instead, so a
    replaced Parameter / buffer (m.weight = nn.Parameter(...), parametrizations, re-initialisation) is seen as a
    new object with its own data_ptr / version.  A REPLACED SUBMODULE at any depth changes the tree identity and
    rebuilds the table (its slots belong to the old submodule's dicts); the table pins the submodules it was
    built from so a freed one can never lend its id() to a replacement.  Only parameters / buffers added to or
    removed from an existing module need the caller's invalidate_caches(m)."""
    tree = module_tree_ids(m)
    hit = cache.get(m)
    if hit is None or hit[2] != tree:
        pslots, bslots = [], []
        for sub in m.modules():
            pslots.extend((sub._parameters, n) for n in sub._parameters)
            bslots.extend((sub._buffers, n) for n in sub._buffers)
        pslots, bslots = tuple(pslots), tuple(bslots)
        hit = (pslots, bslots, tree, pslots + bslots, _module_tree(m), None if extra is None else extra(m))
        cache[m] = hit
    return hit


def tensor_version(t):
    """``t._version``, or None for an inference tensor (a tensor made under ``torch.inference_mode()`` has no
    version counter and reading one raises).  Every version-keyed cache treats None as "not cacheable"."""
    return None if t.is_inference() else t._version


class StreamReady:
    """Publication record for tensors that were built on the current CUDA stream and are cached for later calls.

    PyTorch's stream semantics: work enqueued on stream A is not ordered before work on stream B unless B waits on an
    event recorded on A, and a tensor consumed on B must be ``record_stream``-ed on B so the caching allocator does
    not recycle its storage while B is still reading it.  Create the record right after building a cache entry (the
    event is recorded on the producing stream); call ``use(*tensors)`` on every hit before the tensors reach a
    launch.  Same-stream hits cost one current-stream lookup; a CPU device makes the record inert."""
    __slots__ = ("device", "stream", "event")

    def __init__(self, device):
        import torch
        device = torch.device(device)
        if device.type != "cuda":
            self.device = self.stream = self.event = None
            return
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        s = torch.cuda.current_stream(device)
        self.device, self.stream = device, s.cuda_stream
        self.event = torch.cuda.Event()
        self.event.record(s)

    def use(self, *tensors):
        if self.device is None:
            return
        import torch
        cur = torch.cuda.current_stream(self.device)
        if cur.cuda_stream == self.stream:
            return
        if torch.cuda.is_current_stream_capturing():
            # Inside a CUDA-graph capture a stream may neither wait on an event recorded outside the capture nor
            # query one (capture isolation), and record_stream bookkeeping is meaningless for captured work.  The
            # cached tensors were built before the capture began: torch.cuda.graph synchronizes the device at entry,
            # and a caller of the raw capture_begin() must do the same.
            return
        cur.wait_event(self.event)
        for t in tensors:
            if t is not None and t.is_cuda:
                t.record_stream(cur)


# ---------------------------------------------------------------------------------------------- layout views
# The block's tensors are NCHW shape with channels_last storage; the GEMM kernels consume zero-copy NHWC views.
def require_nchw_cl(x, name: str):
    if x.ndim != 4:
        raise RuntimeError(f"{name}: expected NCHW 4D tensor, got shape={tuple(x.shape)}")
    if not x.is_contiguous(memory_format=__import__("torch").channels_last):
        raise RuntimeError(f"{name}: expected channels_last NCHW tensor, got shape={tuple(x.shape)} stride={tuple(x.stride())}")
    return x


def nchw_cl_to_nhwc(x, name: str):
    x = require_nchw_cl(x, name)
    n, c, h, w = x.shape
    sn, sc, sh, sw = x.stride()
    y = x.as_strided((n, h, w, c), (sn, sh, sw, sc))
    if not y.is_contiguous():
        raise RuntimeError(f"{name}: NHWC view is not contiguous: shape={tuple(y.shape)} stride={tuple(y.stride())}")
    return y


def nhwc_to_nchw_cl(y, expected, name: str):
    if y.ndim != 4 or not y.is_contiguous():
        raise RuntimeError(f"{name}: expected contiguous NHWC kernel output, got shape={tuple(y.shape)} stride={tuple(y.stride())}")
    n, c, h, w = expected
    if tuple(y.shape) != (n, h, w, c):
        raise RuntimeError(f"{name}: expected NHWC {(n, h, w, c)}, got {tuple(y.shape)}")
    sn, sh, sw, sc = y.stride()
    return y.as_strided((n, c, h, w), (sn, sc, sh, sw))
