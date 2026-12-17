# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The public computation entries of the kernel package: readiness, preflight and thin validated
entries over the concrete operation modules.

    from R3GAN2.kernels import api as K
    ready = K.preflight(device, specs)            # build / import every extension the specs need; check every spec
    out = K.ffn_forward(x, params, ig, rg, spec, cache_key=key)
    out, cache = K.ffn_forward_with_cache(x, params, ig, rg, spec, cache_key=key)
    v_x = K.ffn_explicit_vjp(v_out, cache)
    w = K.effective_weight(W, centered=True, scale=s); K.normalize_weight_(W, centered=True)
    y = K.conv2d(x, w, bias, padding=0, groups=g, enable_padding=...); K.resample(x, f, gain, ratio, up)

Every entry (1) requires the device's readiness (``preflight`` succeeded for it; a failed replacement preserves existing readiness),
(2) checks the process precision policy (contract.check_precision), (3) validates its ORIGINAL operands against
the block's descriptor / the operation's general rules BEFORE any preparation, copy, RNG draw or launch, and (4)
calls the designated implementation.  Unsupported requests raise ``UnsupportedOperation``; kernel failures
propagate; nothing substitutes.  The package installer (R3GAN2/kernels/install.py) derives the
descriptors from the constructed models and calls ``preflight`` once; the batteries build descriptors directly.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import torch

from R3GAN2.kernels import contract as C
from R3GAN2.kernels.contract import (   # noqa: F401  (re-exported types)
    FFNCache, FFNParams, FFNSpec, HeadConvSpec, Readiness, ResampleSpec,
)
from R3GAN2.kernels.errors import UnsupportedOperation                               # noqa: F401
from R3GAN2.kernels.ops import pointwise_gemm as _pg

_READY: Dict[int, Readiness] = {}


def _device(device) -> torch.device:
    dev = torch.device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
    if dev.type != "cuda":
        raise UnsupportedOperation(f"the kernel package serves CUDA devices only, got {dev}")
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _cc(dev: torch.device) -> tuple:
    major, minor = torch.cuda.get_device_capability(dev)
    return int(major), int(minor)


# ================================================================================================= readiness
def ready(device) -> Readiness:
    """The readiness of ``device``; UnsupportedOperation when preflight did not succeed for it."""
    dev = _device(device)
    r = _READY.get(dev.index)
    if r is None:
        raise UnsupportedOperation(f"device {dev} is not ready: api.preflight(device, specs) must succeed before any "
                                   f"kernel entry (the installer does it once, before step 1)")
    return r


def readiness(device) -> Optional[Readiness]:
    """The readiness of ``device`` or None (read-only; for status)."""
    try:
        return _READY.get(_device(device).index)
    except UnsupportedOperation:
        return None


def _check_spec(r: Readiness, spec) -> None:
    """One descriptor against the kernels' rules AND the loaded handles' admissibility (nothing launched)."""
    if isinstance(spec, C.FFNSpec):
        C.ffn_capability(spec)
        r.require_training("preflight")
        if spec.batch is None:
            return  # model-only descriptor; invocation selectors need the actual N
        if not r.gconv.in_scope(spec.batch, spec.hidden, spec.res, spec.res):
            raise UnsupportedOperation(f"preflight: the grouped 3x3 kernels do not serve N={spec.batch} C={spec.hidden} "
                                       f"{spec.res}x{spec.res}: {spec.describe()}")
        r.wgrad.wgrad_config(spec.batch, spec.hidden, spec.res, spec.res)
        r.config_for("L1N" if spec.noise else "L1", spec.rows, spec.hidden, spec.cin)
        if spec.boundary == "normal":
            r.config_for("L3", spec.rows, spec.cin, spec.hidden)
        r.tile_for(spec.rows)
        if spec.hidden % 4:
            raise UnsupportedOperation(f"preflight: the db/ds reduction needs hidden % 4 == 0 ({spec.hidden})")
    elif isinstance(spec, C.ResampleSpec):
        C.resample_capability(spec)
    elif isinstance(spec, C.HeadConvSpec):
        C.headconv_capability(spec)
    else:
        raise UnsupportedOperation(f"preflight: unknown descriptor type {type(spec).__name__}")


def _check_spec_static(spec, training: bool) -> None:
    if isinstance(spec, C.FFNSpec):
        C.ffn_capability(spec)
        if not training:
            raise UnsupportedOperation("preflight: FFN descriptors require training readiness")
    elif isinstance(spec, C.ResampleSpec):
        C.resample_capability(spec)
    elif isinstance(spec, C.HeadConvSpec):
        C.headconv_capability(spec)
    else:
        raise UnsupportedOperation(f"preflight: unknown descriptor type {type(spec).__name__}")


def _prepare_readiness(device, specs: Iterable[Any] = (), *, training: bool = True) -> Readiness:
    """Validate metadata, then prepare a private candidate. Failures never change published readiness."""
    specs = tuple(specs)
    for spec in specs:
        _check_spec_static(spec, training)
    dev = _device(device)
    cc = _cc(dev)
    arch = C.arch_of(cc)                       # UnsupportedOperation for a capability outside the table
    C.check_precision()
    old = _READY.get(dev.index)
    if (old is not None and old.cc == cc and old.training == bool(training)
            and old.specs == specs and old.precision == C.precision_snapshot()):
        return old
    from R3GAN2.kernels.ops import blockops, dbds_reduce, normweight, resample
    from R3GAN2.kernels.ops.resample import api as resample_api, poly
    normweight.warm(dev)
    resample.warm(dev)
    poly.warm(dev)
    fields: Dict[str, Any] = dict(arch=arch, normweight=normweight, resample=resample_api)
    if training:
        import importlib
        ops = importlib.import_module(f"R3GAN2.kernels.{arch}").load(dev)      # the package named by the table
        if not isinstance(ops, C.ArchOps) or ops.arch != arch:
            raise UnsupportedOperation(f"preflight: R3GAN2.kernels.{arch}.load returned {type(ops).__name__} for {ops and ops.arch!r}, not "
                                       f"the ArchOps of {arch!r}")
        blockops.warm(dev)
        dbds_reduce.warm(dev)
        for name, obj, members in (("gemm_forward", ops.gemm_fwd, ("l1", "l1n", "l3")),
                                   ("gemm_backward", ops.gemm_bwd, ("dx",)),
                                   ("grouped_conv", ops.gconv, ("gconv32_act", "gconv32_dgrad_slope", "gconv32_conv_slope", "in_scope", "invalidate_caches")
                                    + (("gconv32_dgrad_slope_stats",) if ops.dgrad_stats else ())),
                                   ("grouped_wgrad", ops.wgrad, ("gconv_wgrad", "wgrad_config")),
                                   ("blockops", blockops, ("pack_fwd", "pack_bwd")),
                                   ("dbds_reduce", dbds_reduce, ("reduce_db", "reduce_dbds"))):
            missing = [m for m in members if not callable(getattr(obj, m, None))]
            if missing:
                raise UnsupportedOperation(f"preflight: {arch}.{name} lacks {missing}")
        if not (callable(ops.config_for) and callable(ops.tile_for)):
            raise UnsupportedOperation(f"preflight: {arch} must expose config_for and tile_for")
        fields.update(gemm_fwd=ops.gemm_fwd, gemm_bwd=ops.gemm_bwd, gconv=ops.gconv, wgrad=ops.wgrad, config_for=ops.config_for,
                      tile_for=ops.tile_for, dgrad_stats=bool(ops.dgrad_stats), blockops=blockops, dbds=dbds_reduce)
    r = Readiness(device=dev, cc=cc, training=bool(training), precision=C.precision_snapshot(), specs=tuple(specs), **fields)
    for spec in r.specs:
        _check_spec(r, spec)
    return r


def _publish_readiness(r: Readiness) -> None:
    _READY[r.device.index] = r


def preflight(device, specs: Iterable[Any] = (), *, training: bool = True) -> Readiness:
    """Prepare all required handles and publish only after every check passes.

    Static descriptor rejection precedes warming. Failed attempts preserve existing readiness; identical successful
    requests reuse its identity, so valid explicit-VJP caches remain valid.
    """
    candidate = _prepare_readiness(device, specs, training=training)
    _publish_readiness(candidate)
    return candidate


def _entry(device, what: str) -> Readiness:
    r = ready(device)
    C.check_precision()
    return r


def _require_spec(r: Readiness, spec) -> None:
    """A descriptor that preflight did not check (the batteries' ad-hoc blocks) is checked NOW against the same
    rules and handles; a declared one was checked before step 1.  Either way nothing runs outside the rules."""
    if spec not in r.specs:
        _check_spec(r, spec)


# ================================================================================================= the FFN block
def _spec_of(what: str, x, params, spec) -> FFNSpec:
    """The descriptor of a block call: the caller's (the installer passes the DECLARED one, which carries the batch
    policy) or, for None, the one derived from x's batch / resolution and the parameters (the batteries; the rules
    of _require_spec / validate_ffn_call apply to it all the same)."""
    if spec is None:
        if not (torch.is_tensor(x) and x.dim() == 4 and int(x.shape[2]) == int(x.shape[3])):
            raise UnsupportedOperation(f"{what}: without a descriptor x must be a square 4-D activation, got "
                                       f"{tuple(x.shape) if torch.is_tensor(x) else type(x).__name__}")
        if not isinstance(params, FFNParams):
            raise UnsupportedOperation(f"{what}: params must be a contract.FFNParams, got {type(params).__name__}")
        return params.spec(int(x.shape[0]), int(x.shape[2]))
    if not isinstance(spec, FFNSpec):
        raise UnsupportedOperation(f"{what}: spec must be a contract.FFNSpec descriptor (or None), got {type(spec).__name__}")
    return spec


def ffn_forward(x: torch.Tensor, params: FFNParams, input_gain: torch.Tensor, residual_gain: torch.Tensor,
                spec: Optional[FFNSpec] = None, *, cache_key=None, vjp_recompute: bool = False, _validate_original=None) -> torch.Tensor:
    if not (torch.is_tensor(x) and x.is_cuda):
        raise UnsupportedOperation(f"ffn_forward: x must be a CUDA tensor, got {getattr(x, 'device', type(x).__name__)}")
    if type(vjp_recompute) is not bool:
        raise UnsupportedOperation("vjp_recompute must be a Boolean")
    spec = _spec_of("ffn_forward", x, params, spec)
    r = _entry(x.device, "ffn_forward"); r.require_training("ffn_forward")
    _require_spec(r, spec)
    C.validate_ffn_call(x, params, input_gain, residual_gain, spec)
    from R3GAN2.kernels import ffn
    return ffn.forward(x, params, spec, input_gain, residual_gain, r, cache_key=cache_key, vjp_recompute=vjp_recompute, _validate_original=_validate_original)


def ffn_forward_with_cache(x: torch.Tensor, params: FFNParams, input_gain: torch.Tensor, residual_gain: torch.Tensor,
                           spec: Optional[FFNSpec] = None, *, cache_key=None, keep_input: bool = False, vjp_recompute: bool = False, _validate_original=None):
    if not (torch.is_tensor(x) and x.is_cuda):
        raise UnsupportedOperation(f"ffn_forward_with_cache: x must be a CUDA tensor, got {getattr(x, 'device', type(x).__name__)}")
    if type(vjp_recompute) is not bool:
        raise UnsupportedOperation("vjp_recompute must be a Boolean")
    spec = _spec_of("ffn_forward_with_cache", x, params, spec)
    r = _entry(x.device, "ffn_forward_with_cache"); r.require_training("ffn_forward_with_cache")
    _require_spec(r, spec)
    C.validate_ffn_call(x, params, input_gain, residual_gain, spec)
    from R3GAN2.kernels import ffn
    return ffn.forward_with_cache(x, params, spec, input_gain, residual_gain, r, cache_key=cache_key, keep_input=keep_input, vjp_recompute=vjp_recompute, _validate_original=_validate_original)


def ffn_explicit_vjp(v_out: torch.Tensor, cache: FFNCache, *, keep_input_dependency: bool = False) -> torch.Tensor:
    from R3GAN2.kernels import ffn
    if not isinstance(cache, FFNCache):
        raise UnsupportedOperation("ffn_explicit_vjp: the cache did not come from ffn_forward_with_cache")
    if not (torch.is_tensor(v_out) and v_out.is_cuda):
        raise UnsupportedOperation(f"ffn_explicit_vjp: v must be a CUDA tensor, got {getattr(v_out, 'device', type(v_out).__name__)}")
    C.check_precision()
    r = cache.ready
    if not isinstance(r, Readiness):
        raise UnsupportedOperation("ffn_explicit_vjp: cache has no preflight readiness")
    if r.device != v_out.device:
        raise UnsupportedOperation("ffn_explicit_vjp: cached readiness does not match the cotangent device")
    r.require_training("ffn_explicit_vjp")
    C.validate_ffn_call(v_out, cache.params, cache.input_gain, cache.residual_gain, cache.spec, cotangent=True)
    return ffn.explicit_vjp(v_out, cache, keep_input_dependency=keep_input_dependency)


def invalidate_caches(params: Optional[FFNParams] = None, device=None) -> None:
    """Drop the derived-operand caches of one block / every block after a write that bypasses the version counters
    (``.data`` in place) or a structural change."""
    from R3GAN2.kernels import ffn
    ffn.invalidate_caches(params, readiness(device) if device is not None else None)
    if device is None:
        for r in _READY.values():
            if r.gconv is not None:
                r.gconv.invalidate_caches(None if params is None else ffn._fo._L2_KEYS.get(params.W2))


# ================================================================================================= effective weights
def _require_weight(W, what: str) -> Readiness:
    if not (torch.is_tensor(W) and W.is_cuda):
        raise UnsupportedOperation(f"{what}: a CUDA tensor is required, got {getattr(W, 'device', type(W).__name__)}")
    r = _entry(W.device, what)
    from R3GAN2.kernels.ops.normweight import validate_weight
    validate_weight(W)
    return r


def _require_scalar(v, what: str) -> float:
    import math
    if torch.is_tensor(v):
        raise UnsupportedOperation(f"{what}: a scalar scale / gain is required (a per-channel gain is applied by the caller "
                                   f"after the call), got a tensor of shape {tuple(v.shape)}")
    f = float(v)
    if not math.isfinite(f):
        raise UnsupportedOperation(f"{what}: the scale / gain must be finite, got {v!r}")
    return f


def _require_dtype(dtype, what: str) -> torch.dtype:
    if dtype is None:
        return torch.float32
    if dtype not in (torch.float32, torch.bfloat16):
        raise UnsupportedOperation(f"{what}: the output dtype must be fp32 or bf16, got {dtype}")
    return dtype


def effective_weight(W: torch.Tensor, *, centered: bool, scale, dtype=None) -> torch.Tensor:
    """``scale * Normalize(center(W))`` cast to ``dtype`` (None: fp32) on the fused normweight kernel (fp32
    mathematics, one cast at the end; rows of W are the output channels); differentiable wrt W (first order)."""
    r = _require_weight(W, "effective_weight")
    s = _require_scalar(scale, "effective_weight")
    out = _require_dtype(dtype, "effective_weight")
    return r.normweight.effective_weight(W, bool(centered), s, out)


def pointwise_effective(W: torch.Tensor, *, centered: bool, gain=1.0, dtype=None):
    """(w [Cout, Cin, 1, 1], b [Cout]) of a biased 1x1 whose raw weight carries the bias in its last input column:
    normalized at 1/sqrt(K), the weight multiplied by the scalar ``gain``, both cast to ``dtype``."""
    import math
    r = _require_weight(W, "pointwise_effective")
    if W.dim() != 4 or tuple(W.shape[2:]) != (1, 1) or W.shape[1] < 2:
        raise UnsupportedOperation(f"pointwise_effective: a [Cout, Cin + 1, 1, 1] raw weight is required, got {tuple(W.shape)}")
    g = _require_scalar(gain, "pointwise_effective")
    out = _require_dtype(dtype, "pointwise_effective")
    f = r.normweight.effective_weight(W, bool(centered), 1.0 / math.sqrt(W[0].numel()), torch.float32)
    b = f[:, -1, 0, 0].contiguous()
    w = f[:, :-1, :, :]
    if g != 1.0:
        w = w * g
    if out is not torch.float32:
        w, b = w.to(out), b.to(out)
    return w, b


@torch.no_grad()
def normalize_weight_(W: torch.Tensor, *, centered: bool) -> None:
    """In-place forced renormalization of a raw weight at scale 1 (the same kernel as effective_weight)."""
    r = _require_weight(W, "normalize_weight_")
    W.copy_(r.normweight.effective_weight(W.detach(), bool(centered), 1.0, torch.float32))


# ================================================================================================= heads / resamplers
def conv2d(x, w, bias=None, *, padding=0, groups=1, enable_padding: bool = True):
    """The head islands' fp32 GEMM routes (ops/pointwise_gemm: pointwise SGEMM / full-field batched GEMM); anything
    else raises there."""
    if not (torch.is_tensor(x) and x.is_cuda):
        raise UnsupportedOperation(f"conv2d: x must be a CUDA tensor, got {getattr(x, 'device', type(x).__name__)}")
    _entry(x.device, "conv2d")
    return _pg.conv2d(x, w, bias, padding=padding, groups=groups, enable_padding=enable_padding)


def conv_transpose2d(v, w, *, padding=0, groups=1):
    if not (torch.is_tensor(v) and v.is_cuda):
        raise UnsupportedOperation(f"conv_transpose2d: v must be a CUDA tensor, got {getattr(v, 'device', type(v).__name__)}")
    _entry(v.device, "conv_transpose2d")
    return _pg.conv_transpose2d(v, w, padding=padding, groups=groups)


def resample(x, kernel, channel_gain, ratio: int, up: bool):
    if not (torch.is_tensor(x) and x.is_cuda):
        raise UnsupportedOperation(f"resample: x must be a CUDA tensor, got {getattr(x, 'device', type(x).__name__)}")
    r = _entry(x.device, "resample")
    return r.resample.resample(x, kernel, channel_gain, int(ratio), bool(up))


def resample_explicit_vjp(v, kernel, input_shape, channel_gain, ratio: int, up: bool):
    if not (torch.is_tensor(v) and v.is_cuda):
        raise UnsupportedOperation(f"resample_explicit_vjp: v must be a CUDA tensor, got {getattr(v, 'device', type(v).__name__)}")
    r = _entry(v.device, "resample_explicit_vjp")
    return r.resample.explicit_vjp(v, kernel, tuple(input_shape), channel_gain, int(ratio), bool(up))


# ================================================================================================= status
def kernel_readiness(device=None) -> Dict[str, Any]:
    """Read-only: the readiness of ``device`` as plain values (None when not ready)."""
    r = readiness(device)
    if r is None:
        return {"ready": False, "device": str(device)}
    return {"ready": True, "device": str(r.device), "cc": r.cc, "arch": r.arch, "training": r.training,
            "hardware_verified": r.arch not in C.HARDWARE_UNVERIFIED,
            "specs": [s.describe() for s in r.specs], "precision": list(r.precision)}
