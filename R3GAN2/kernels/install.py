# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Transactional, instance-local installation into the optimized model containers.

Only supplied instances are bound. Deepcopy and pickle copies use their base
methods, independently of the original objects and CUDA readiness. The installer
owns model inspection; the numerical modules do not import model implementations.
"""
from __future__ import annotations

import math
from types import MappingProxyType
import weakref
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from R3GAN2 import MagnitudePreservingLayers as MPL
from R3GAN2 import Networks as NW
from R3GAN2 import Resamplers as RS
from R3GAN2.kernels import api as K
from R3GAN2.kernels.contract import FFNCache, FFNParams, FFNSpec, HeadConvSpec, ResampleSpec
from R3GAN2.kernels.errors import UnsupportedOperation

__all__ = ["install_kernels", "kernel_status"]


def _readonly(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _readonly(v) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return tuple(_readonly(v) for v in value)
    return value


class Bound:
    """One instance binding: ``fn(binding, module, *args, **kwargs)`` runs the kernel-backed implementation on the
    owning module; ``data`` is what the installer declared for this module (the block's boundary and recompute policy).  The module is held weakly (no reference cycle through its __dict__)."""
    __slots__ = ("fn", "name", "kind", "data", "_owner", "__weakref__")

    def __init__(self, fn: Callable, owner: torch.nn.Module, name: str, kind: str, data: Any = None):
        self.fn, self.name, self.kind, self.data = fn, str(name), str(kind), data
        self._owner = weakref.ref(owner)

    @property
    def owner(self):
        return self._owner()

    def __call__(self, *args, **kwargs):
        owner = self._owner()
        if owner is None:
            raise RuntimeError(f"{self.kind}.{self.name}: the bound module no longer exists")
        return self.fn(self, owner, *args, **kwargs)

    def same_as(self, other: "Bound", owner) -> bool:
        return (isinstance(other, Bound) and other.fn is self.fn and other._owner() is owner
                and other.name == self.name and other.data == self.data)

    def __repr__(self):
        return f"Bound({self.kind}.{self.name} -> {getattr(self.fn, '__name__', self.fn)})"


def _module_getstate(b, self):
    # Installed methods belong to this process, not to copies or checkpoints.
    return {name: value for name, value in torch.nn.Module.__getstate__(self).items()
            if not isinstance(value, Bound)}


# ================================================================================================= the block's raw parameters
def ffn_params(block: NW.FeedForwardNetwork, boundary="normal") -> FFNParams:
    """A feed-forward block as the kernel package's FFNParams: the raw fp32 weights (W1 with its bias / noise
    columns, the grouped 3x3 W2, the 1x1 W3), the centering flags, the group count, the leaky slope, the activation
    gain, whether LinearLayer1 injects noise (Cin + 2 input columns instead of Cin + 1) and the block's precision
    boundary supplied by topology inspection.  Built per
    call from the live tensors (never cached on the module)."""
    W1 = block.LinearLayer1.Weight.Weight
    W3 = block.LinearLayer3.Weight.Weight
    return FFNParams(
        W1=W1, W2=block.LinearLayer2.Weight.Weight, W3=W3,
        centered=(bool(block.LinearLayer1.Weight.Centered), bool(block.LinearLayer2.Weight.Centered),
                  bool(block.LinearLayer3.Weight.Centered)),
        groups=int(block.LinearLayer2.Groups), alpha=float(block.NonLinearity.α), act_gain=float(block.NonLinearity.Gain),
        noise=int(W1.shape[1]) == int(W3.shape[0]) + 2,
        boundary=boundary)


# ================================================================================================= bound implementations
# Every implementation takes (binding, module, ...) and has the model method's signature after that.

class _OriginalParameters:
    """Metadata validator for a graph, with no strong reference to its model."""
    def __init__(self, module, params, gain_source=None):
        self.owner, self.params = weakref.ref(module), params
        self.gain_source = gain_source
        from R3GAN2.kernels.ffn import _versioned_state
        group = gain_source[0]() if gain_source is not None else None
        self.gains = tuple(_versioned_state("original residual gain", a.Value)
                           for a in list(group.ParametrizedAlphas)[:gain_source[1]+1]) if group is not None else ()

    def __call__(self):
        owner = self.owner()
        if owner is not None and ffn_params(owner, self.params.boundary) != self.params:
            raise UnsupportedOperation("ffn: stale original model parameters or metadata replaced since forward")
        if self.gain_source is not None:
            group = self.gain_source[0]()
            if group is not None:
                current = list(group.ParametrizedAlphas)[:self.gain_source[1]+1]
                if len(current) != len(self.gains) or any(a.Value is not saved[1] for a,saved in zip(current,self.gains)):
                    raise UnsupportedOperation("ffn: stale original residual gain replaced since forward")
            from R3GAN2.kernels.ffn import _validate_state
            _validate_state(self.gains)


def _ffn_forward(b: Bound, self, x, InputGain, ResidualGain, cache_key=None):
    from R3GAN2.kernels.ffn import _needs_backward
    params = ffn_params(self, b.data[0])
    return K.ffn_forward(x, params, InputGain, ResidualGain, cache_key=cache_key, vjp_recompute=b.data[1],
                         _validate_original=(_OriginalParameters(self, params, b.data[2])
                                             if _needs_backward(x, params, InputGain, ResidualGain) else None))


def _ffn_forward_with_cache(b: Bound, self, x, InputGain, ResidualGain, cache_key=None):
    params = ffn_params(self, b.data[0])
    out, kc = K.ffn_forward_with_cache(x, params, InputGain, ResidualGain, cache_key=cache_key, vjp_recompute=b.data[1],
                                      _validate_original=_OriginalParameters(self, params, b.data[2]))
    cache = dict(Layer=self, kernel=kc)
    return out, cache


def _ffn_explicit_vjp(b: Bound, self, v_out, cache):
    kc = cache.get("kernel") if isinstance(cache, dict) else None
    if not isinstance(kc, FFNCache):
        raise UnsupportedOperation("FeedForwardNetwork.explicit_vjp: the cache did not come from forward_with_cache "
                                   "(no kernel cache)")
    if cache.get("Layer") is not self or kc.params != ffn_params(self, b.data[0]):
        raise UnsupportedOperation("FeedForwardNetwork.explicit_vjp: stale cache; layer or parameters replaced")
    return K.ffn_explicit_vjp(v_out, kc)


def _nw_forward(b: Bound, self):
    return K.effective_weight(self.Weight, centered=self.Centered, scale=1.0)


def _nw_normalize(b: Bound, self):
    K.normalize_weight_(self.Weight, centered=self.Centered)


def _wnc_effective_weight(b: Bound, self, DType=None, Gain=1):
    W = self.Weight.Weight
    k = W[0].numel()
    if torch.is_tensor(Gain):        # the aggregation layer's per-channel gain: normalize, ONE broadcast multiply, cast
        w = K.effective_weight(W, centered=self.Weight.Centered, scale=1.0 / math.sqrt(k)) * Gain
        return w if DType is None else w.to(DType)
    return K.effective_weight(W, centered=self.Weight.Centered, scale=Gain / math.sqrt(k), dtype=DType)


def _wnc_forward(b: Bound, self, x, Gain=1):
    if x.dtype is not torch.float32:
        raise UnsupportedOperation("standalone head convolutions/linear layers require float32")
    w = self.EffectiveWeight(x.dtype, Gain=Gain)
    if w.ndim == 2:                  # the 2-D Linear layers: a plain fp32 GEMM of the process
        return x @ w.t()
    return K.conv2d(x, w, padding=self.Padding(w), groups=self.Groups, enable_padding=self.EnablePadding)


def _bpc_effective_weight_bias(b: Bound, self, DType=None, Gain=1):
    return K.pointwise_effective(self.Weight.Weight, centered=self.Weight.Centered, gain=Gain, dtype=DType)


def _bpc_forward(b: Bound, self, x, Gain=1):
    w, bias = self.EffectiveWeightBias(x.dtype, Gain=Gain)
    return K.conv2d(x, w, bias)


def _noise_only_in_ffn(b: Bound, self, *args, **kwargs):
    raise UnsupportedOperation("installed noise injection is served inside its fused FFN only")


def _gb_effective_basis(b: Bound, self):
    return K.effective_weight(self.Basis.Weight, centered=self.Basis.Centered, scale=1.0)


def _ce_effective_weight(b: Bound, self, DType=None):
    return K.effective_weight(self.Weight.Weight, centered=self.Weight.Centered, scale=1.0, dtype=DType)


def _rs_forward(b: Bound, self, x, channel_gain=None):
    return K.resample(x, self.Kernel, channel_gain, b.data[0], b.data[1])


def _rs_explicit_vjp(b: Bound, self, v, input_shape, channel_gain=None):
    return K.resample_explicit_vjp(v, self.Kernel, input_shape, channel_gain, b.data[0], b.data[1])


def _dh_explicit_vjp(b: Bound, self, v, cache):
    """The discriminator head's explicit VJP: Linear -> lrelu -> basis (full-field transpose GEMM) -> lrelu ->
    biased 1x1 (pointwise transpose GEMM) -> NCHW/NHWC boundary -> the head downsampler's VJP."""
    w3 = self.LinearLayer3.EffectiveWeight(v.dtype)
    v = v @ w3
    # Match the forward activation's autograd order: gain first, then the
    # sign-bit-selected slope. Precombining gain*alpha changes FP32 rounding
    # and can cross a later BF16 boundary in the explicit R1 path.
    v = v * self.NonLinearity.Gain
    v = torch.where(torch.signbit(cache["y2"]), v * self.NonLinearity.α, v)
    basis = self.LinearLayer2.Basis
    w2 = basis.EffectiveWeight(v.dtype)
    v = v.view(v.shape[0], w2.shape[0], 1, 1)
    v = K.conv_transpose2d(v, w2, padding=basis.Padding(w2), groups=basis.Groups)
    v = v * self.NonLinearity.Gain
    v = torch.where(torch.signbit(cache["y1"]), v * self.NonLinearity.α, v)
    w1, _ = self.LinearLayer1.EffectiveWeightBias(v.dtype)
    v = K.conv_transpose2d(v, w1)
    v = NW.ToChannelsLast(v)
    v = self.Resampler.explicit_vjp(v, input_shape=cache["x_shape"], channel_gain=cache["Gain"])
    return v


@dataclass(frozen=True)
class ModelRequirements:
    specs: tuple
    device: torch.device
    input_channels: int
    resolution: Optional[int]
    condition_channels: Optional[int]


def _with_batch(spec, batch):
    if isinstance(spec, (FFNSpec, ResampleSpec)):
        return replace(spec, batch=batch)
    if isinstance(spec, HeadConvSpec):
        return replace(spec, x_shape=(batch, *spec.x_shape[1:]))
    raise UnsupportedOperation(f"unknown operation descriptor: {type(spec).__name__}")


def _check_invocation(binding, x, discriminator, y=None):
    requirements = binding.data
    if not (torch.is_tensor(x) and x.is_cuda and x.device == requirements.device
            and x.ndim == (4 if discriminator else 2)
            and x.dtype is torch.float32 and x.shape[0] > 0):
        raise UnsupportedOperation("installed model: positive fp32 input with the model's rank on its installed CUDA device required")
    layout = x.is_contiguous() or (discriminator and x.is_contiguous(memory_format=torch.channels_last))
    if x.shape[1] != requirements.input_channels or not layout or x.data_ptr() % 4:
        raise UnsupportedOperation("installed model: input channels, contiguous layout, or fp32 alignment invalid")
    if discriminator and tuple(x.shape[2:]) != (requirements.resolution, requirements.resolution):
        raise UnsupportedOperation("installed discriminator: input resolution disagrees with its stage/head geometry")
    if requirements.condition_channels is not None:
        if not (torch.is_tensor(y) and y.device == requirements.device and y.dtype is torch.float32
                and tuple(y.shape) == (x.shape[0], requirements.condition_channels)
                and y.is_contiguous() and y.data_ptr() % 4 == 0):
            raise UnsupportedOperation("installed model: conditioning requires contiguous fp32 [batch, classes] on the installed device")
    ready = K._entry(x.device, "installed model")
    for spec in requirements.specs:
        K._check_spec(ready, _with_batch(spec, int(x.shape[0])))


def _image_forward(b, self, x, Gain=1):
    from R3GAN2.kernels.ops.cublas_1x1 import image_projection, validate_image_input
    validate_image_input(x, extraction=b.data)
    if x.shape[1] != self.Weight.Weight.shape[1]:
        raise UnsupportedOperation("image projection: original input channel count disagrees with weight")
    return image_projection(x, self.EffectiveWeight(None, Gain=Gain), extraction=b.data)


def _generator_forward(b, self, x, y=None):
    _check_invocation(b, x, False, y)
    x = torch.cat([x, self.EmbeddingLayer(y)], dim=1) if hasattr(self, "EmbeddingLayer") else x
    x = self.Head(x).contiguous(memory_format=torch.channels_last)
    for layer, transition in zip(self.MainLayers[:-1], self.TransitionLayers):
        x, variance = layer(x)
        x = transition(x, Gain=torch.rsqrt(variance))
    x, variance = self.MainLayers[-1](x)
    gain = self.Gain * torch.rsqrt(variance).view(1, -1, 1, 1)
    return self.AggregationLayer(x, Gain=gain)


def _discriminator_prepare_inputs(b, self, x, y=None):
    """Shared image entry for ordinary and cached/explicit discriminator calls."""
    _check_invocation(b, x, True, y)
    if hasattr(self, "EmbeddingLayer"):
        y = self.EmbeddingLayer(y)
    return self.ExtractionLayer(x), y


def _discriminator_extraction_vjp(b, self, v, input_spec):
    """Transpose the image entry and restore the original FP32 image layout."""
    from R3GAN2.kernels.ops.cublas_1x1 import image_input_vjp, validate_image_input
    validate_image_input(v, extraction=False)
    shape, dtype, channels_last = input_spec
    weight = self.ExtractionLayer.Weight.Weight
    expected = (shape[0], weight.shape[0], *shape[2:])
    if (dtype is not torch.float32 or tuple(v.shape) != expected
            or shape[1] != weight.shape[1] or v.device != b.data.device or v.device != weight.device):
        raise UnsupportedOperation("extraction VJP: cotangent and original FP32 image metadata disagree")
    gx = image_input_vjp(v, self.ExtractionLayer.EffectiveWeight(None), extraction=True)
    layout = torch.channels_last if channels_last else torch.contiguous_format
    return gx.contiguous(memory_format=layout)


def _discriminator_forward(b, self, x, y=None):
    x, y = self._prepare_inputs(x, y)
    for layer, transition in zip(self.MainLayers[:-1], self.TransitionLayers):
        x, variance = layer(x)
        x = transition(x, Gain=torch.rsqrt(variance))
    x, variance = self.MainLayers[-1](x)
    x = self.Head(x, Gain=torch.rsqrt(variance))
    if hasattr(self, "EmbeddingLayer"):
        x = (x * y / math.sqrt(y.shape[1])).sum(dim=1, keepdim=True)
    return x.view(x.shape[0])


# ================================================================================================= the table
@dataclass(frozen=True)
class Binding:
    """One original model method and its designated installed implementation."""
    cls: type
    name: str
    implementation: Callable
    data: Optional[str] = None


TABLE: Tuple[Binding, ...] = (
    Binding(NW.Generator, 'forward', _generator_forward),
    Binding(NW.Discriminator, 'forward', _discriminator_forward),
    Binding(NW.Discriminator, '_prepare_inputs', _discriminator_prepare_inputs),
    Binding(NW.Discriminator, '_extraction_vjp', _discriminator_extraction_vjp),
    Binding(NW.FeedForwardNetwork, 'forward', _ffn_forward, 'ffn_spec'),
    Binding(NW.FeedForwardNetwork, 'forward_with_cache', _ffn_forward_with_cache, 'ffn_spec'),
    Binding(NW.FeedForwardNetwork, 'explicit_vjp', _ffn_explicit_vjp, 'ffn_spec'),
    Binding(MPL.NormalizedWeight, 'forward', _nw_forward),
    Binding(MPL.NormalizedWeight, 'NormalizeWeight', _nw_normalize),
    Binding(MPL.WeightNormalizedConvolution, 'EffectiveWeight', _wnc_effective_weight),
    Binding(MPL.WeightNormalizedConvolution, 'forward', _wnc_forward),
    Binding(MPL.BiasedPointwiseConvolution, 'EffectiveWeightBias', _bpc_effective_weight_bias),
    Binding(MPL.BiasedPointwiseConvolution, 'forward', _bpc_forward),
    Binding(MPL.BiasedPointwiseConvolutionWithNoiseInjection, 'forward', _noise_only_in_ffn),
    Binding(MPL.GenerativeBasis, 'EffectiveBasis', _gb_effective_basis),
    Binding(MPL.ClassEmbedder, 'EffectiveWeight', _ce_effective_weight),
    Binding(RS.InterpolativeUpsampler, 'forward', _rs_forward),
    Binding(RS.InterpolativeUpsampler, 'explicit_vjp', _rs_explicit_vjp),
    Binding(RS.InterpolativeDownsampler, 'forward', _rs_forward),
    Binding(RS.InterpolativeDownsampler, 'explicit_vjp', _rs_explicit_vjp),
    Binding(RS.PolyphaseUpsampler, 'forward', _rs_forward),
    Binding(RS.PolyphaseUpsampler, 'explicit_vjp', _rs_explicit_vjp),
    Binding(RS.PolyphaseDownsampler, 'forward', _rs_forward),
    Binding(RS.PolyphaseDownsampler, 'explicit_vjp', _rs_explicit_vjp),
    Binding(NW.DiscriminativeHead, 'explicit_vjp', _dh_explicit_vjp),
)
_BY_TYPE: Dict[type, Tuple[Binding, ...]] = {}
for _b in TABLE:
    _BY_TYPE.setdefault(_b.cls, ())
    _BY_TYPE[_b.cls] = _BY_TYPE[_b.cls] + (_b,)


# ================================================================================================= model inspection
def _unwrap(net):
    """training/networks.py wraps the R3GAN2 model as ``.Model``; accept either."""
    if isinstance(net, torch.nn.parallel.DistributedDataParallel):
        net = net.module
    inner = getattr(net, "Model", None)
    return inner if isinstance(inner, (NW.Generator, NW.Discriminator)) else net


def _device_of(nets: Sequence[torch.nn.Module]) -> torch.device:
    devs = set()
    for net in nets:
        for t in list(net.parameters()) + list(net.buffers()):
            devs.add(t.device)
    if not devs:
        raise UnsupportedOperation("install: the models have no parameters")
    if len(devs) != 1:
        raise UnsupportedOperation(f"install: every parameter / buffer of the installed models must live on ONE CUDA device, "
                                   f"found {sorted(str(d) for d in devs)}")
    dev = devs.pop()
    if dev.type != "cuda":
        raise UnsupportedOperation(f"install: the models must be on a CUDA device, they are on {dev}")
    return dev


def _basis_size(weight: torch.Tensor, what: str) -> int:
    if weight.dim() != 4 or weight.shape[-1] != weight.shape[-2]:
        raise UnsupportedOperation(f"{what}: the head basis must be a square 4-D weight, got {tuple(weight.shape)}")
    return int(weight.shape[-1])


def _ffn_res_specs(net, batch: int, ffn_res: Callable[[int], int]) -> List[Tuple[NW.FeedForwardNetwork, FFNSpec]]:
    out = []
    for i, group in enumerate(net.MainLayers):
        res = ffn_res(i)
        for block in group.Layers:
            if type(block) is not NW.FeedForwardNetwork:
                raise UnsupportedOperation(f"install: MainLayers[{i}] holds a {type(block).__name__}; only "
                                           f"FeedForwardNetwork blocks are served")
            boundary = ("fp32_in" if isinstance(net, NW.Generator) and i == 0 and block is group.Layers[0]
                        else "fp32_out" if isinstance(net, NW.Discriminator) and i == len(net.MainLayers)-1 and block is group.Layers[-1]
                        else "normal")
            out.append((block, ffn_params(block, boundary).spec(batch, res)))
    return out


def generator_requirements(G: NW.Generator, batch: int):
    """(block -> FFNSpec) pairs, resampler descriptors and head descriptors of a constructed Generator at one
    per-call batch: head island at the basis size s (s x s) -> head upsampler -> stage i at s * 2^(i+1)."""
    s = _basis_size(G.Head.LinearLayer2.Basis.Weight, "Generator")
    hidden_head = int(G.Head.LinearLayer2.Basis.Weight.shape[0])
    width0 = int(G.Head.LinearLayer3.Weight.Weight.shape[0])
    heads = [HeadConvSpec("pointwise", False, (batch, hidden_head, s, s), tuple(int(v) for v in G.Head.LinearLayer3.Weight.Weight.shape), 1, False)]
    res_ = [ResampleSpec(batch, width0, s, 1, True, torch.float32, False, False)]        # head upsampler, no gain
    ffn = _ffn_res_specs(G, batch, lambda i: s * 2 ** (i + 1))
    res = 2 * s
    for i, group in enumerate(G.MainLayers):
        if i < len(G.TransitionLayers):
            t = G.TransitionLayers[i]
            res_.append(ResampleSpec(batch, int(group.Layers[0].LinearLayer3.Weight.Weight.shape[0]), res, int(t.Resampler.ChannelRatio), True, torch.bfloat16, True, False))
            res *= 2
    return ffn, res_, heads


def discriminator_requirements(D: NW.Discriminator, batch: int):
    """The same for a Discriminator: stage i at s * 2^(n - i) (n stages), the transitions and the head downsampler
    with their explicit VJPs, the head island's GEMMs and their transposes."""
    basis = D.Head.LinearLayer2.Basis
    s = _basis_size(basis.Weight.Weight, "Discriminator")
    n = len(D.MainLayers)
    ffn = _ffn_res_specs(D, batch, lambda i: s * 2 ** (n - i))
    res_, res = [], s * 2 ** n
    for i, group in enumerate(D.MainLayers):
        if i < len(D.TransitionLayers):
            t = D.TransitionLayers[i]
            res_.append(ResampleSpec(batch, int(group.Layers[0].LinearLayer3.Weight.Weight.shape[0]), res, int(t.Resampler.ChannelRatio), False, torch.bfloat16, True, True))
            res //= 2
    width = int(D.MainLayers[-1].Layers[0].LinearLayer3.Weight.Weight.shape[0])
    res_.append(ResampleSpec(batch, width, res, 1, False, torch.float32, True, True))       # head downsampler
    w1 = D.Head.LinearLayer1.Weight.Weight                                                 # [hidden, width + 1, 1, 1]
    hidden = int(w1.shape[0])
    wb = tuple(int(v) for v in basis.Weight.Weight.shape)
    heads = [HeadConvSpec("pointwise", False, (batch, width, s, s), (hidden, width, 1, 1), 1, True),
             HeadConvSpec("fullfield", False, (batch, hidden, s, s), wb, int(basis.Groups), False),
             HeadConvSpec("fullfield", True, (batch, hidden, 1, 1), wb, int(basis.Groups), False),
             HeadConvSpec("pointwise", True, (batch, hidden, s, s), (hidden, width, 1, 1), 1, False)]
    return ffn, res_, heads


def _requirements(net, batch: int):
    net = _unwrap(net)
    if isinstance(net, NW.Generator):
        return generator_requirements(net, batch)
    if isinstance(net, NW.Discriminator):
        return discriminator_requirements(net, batch)
    raise UnsupportedOperation(f"install: {type(net).__name__} is neither R3GAN2.Networks.Generator nor Discriminator")


def _model_requirements(net):
    inner = _unwrap(net)
    ffn, resamplers, heads = _requirements(inner, None)
    embedding = getattr(inner, "EmbeddingLayer", None)
    classes = int(embedding.Weight.Weight.shape[0]) if embedding is not None else None
    if isinstance(inner, NW.Discriminator):
        weight = inner.ExtractionLayer.Weight.Weight
        channels, resolution = int(weight.shape[1]), ffn[0][1].res
    else:
        weight = inner.Head.LinearLayer1.Weight.Weight
        channels = int(weight.shape[1]) - 1 - (int(embedding.Weight.Weight.shape[1]) if embedding is not None else 0)
        resolution = None
    return ModelRequirements(tuple(dict.fromkeys([s for _, s in ffn] + resamplers + heads)),
                             weight.device, channels, resolution, classes)


def training_requirements(G, D, g_batch_gpu=None, d_batch_gpu=None):
    """Every descriptor the trainer's step needs at one per-call batch (both nets run at it in both phases):
    ({block: FFNSpec}, resample specs, head specs), deduplicated in order."""
    blocks: Dict[NW.FeedForwardNetwork, FFNSpec] = {}
    res_, heads = [], []
    for net, batch in ((G, g_batch_gpu), (D, d_batch_gpu)):
        f, r, h = _requirements(net, batch)
        for block, spec in f:
            blocks[block] = spec
        res_ += r
        heads += h
    return blocks, list(dict.fromkeys(res_)), list(dict.fromkeys(heads))


# ================================================================================================= the transaction
class _Transaction:
    """Records every instance __dict__ entry it changes; ``rollback`` restores exactly those."""

    def __init__(self):
        self.log: List[Tuple[torch.nn.Module, str, bool, Any]] = []
        self.changed = 0

    def set(self, module: torch.nn.Module, name: str, value: Any) -> None:
        d = module.__dict__
        self.log.append((module, name, name in d, d.get(name)))
        d[name] = value
        self.changed += 1

    def delete(self, module: torch.nn.Module, name: str) -> None:
        d = module.__dict__
        if name in d:
            self.log.append((module, name, True, d[name]))
            del d[name]
            self.changed += 1

    def rollback(self) -> None:
        for module, name, had, prev in reversed(self.log):
            if had:
                module.__dict__[name] = prev
            else:
                module.__dict__.pop(name, None)
        self.log.clear()


def _plan(nets, blocks, vjp_recompute=False):
    """Prepare instance bindings without changing any module."""
    plan = []
    gain_sources = {block: (weakref.ref(group), i) for net in nets
                    for group in _unwrap(net).MainLayers for i,block in enumerate(group.Layers)}
    for net in nets:
        requirements = _model_requirements(net)
        for module in _unwrap(net).modules():
            for binding in _BY_TYPE.get(type(module), ()):
                data = None
                if isinstance(module, (NW.Generator, NW.Discriminator)):
                    data = requirements
                elif binding.data == "ffn_spec":
                    if module not in blocks:
                        raise UnsupportedOperation("install: FFN block outside MainLayers has no descriptor")
                    data = (blocks[module].boundary, vjp_recompute, gain_sources[module])
                elif isinstance(module, (RS.InterpolativeUpsampler, RS.InterpolativeDownsampler,
                                         RS.PolyphaseUpsampler, RS.PolyphaseDownsampler)):
                    data = (getattr(module, "ChannelRatio", 1), isinstance(module, (RS.InterpolativeUpsampler, RS.PolyphaseUpsampler)))
                plan.append((module, binding.name, binding.implementation, data))
    for net in nets:
        inner = _unwrap(net)
        layer = inner.AggregationLayer if isinstance(inner, NW.Generator) else inner.ExtractionLayer
        plan = [p for p in plan if not (p[0] is layer and p[1] == "forward")]
        plan.append((layer, "forward", _image_forward, isinstance(inner, NW.Discriminator)))
    plan += [(module, '__getstate__', _module_getstate, None)
             for module in dict.fromkeys(p[0] for p in plan)]
    return plan


def _commit(plan, tx=None) -> Tuple[int, int]:
    """Bind every planned entry; on any failure restore what changed and re-raise.  Returns (bound, unchanged)."""
    tx, bound, unchanged = tx or _Transaction(), 0, 0
    try:
        for module, name, impl, data in plan:
            kind = type(module).__name__
            cur = module.__dict__.get(name)
            new = Bound(impl, module, name, kind, data)
            if isinstance(cur, Bound) and new.same_as(cur, module):
                unchanged += 1
                continue
            tx.set(module, name, new)
            bound += 1
    except BaseException:
        tx.rollback()
        raise
    return bound, unchanged


# ================================================================================================= public entries
def _precision_settings():
    settings = [(torch.backends.cuda.matmul, "allow_tf32", False),
                (torch.backends.cudnn, "allow_tf32", False),
                (torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", False),
                (torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", False)]
    # New PyTorch precision API: snapshot the raw values at each level, including
    # "none" inheritance, so a failed attempt restores the process exactly.
    # Importing torch.nn may replace cudnn.rnn with its Python helper module;
    # assigning an attribute on that module would not set the backend flag.
    rnn_precision = torch.backends._FP32Precision("cuda", "rnn")
    for obj in (torch.backends, torch.backends.cuda.matmul, torch.backends.cudnn,
                torch.backends.cudnn.conv, rnn_precision):
        settings.append((obj, "fp32_precision", "ieee"))
    return settings


def install_kernels(G, D, *, vjp_recompute=False, g_batch_gpu=None, d_batch_gpu=None):
    """Install strict kernels; hints preflight N without restricting later calls.

    vjp_recompute drops only VJP u2/t1 and regenerates them during its backward.
    Identical installs preserve bindings and readiness. Outstanding graphs keep
    their original policy and operands. Copies return to independent base methods.
    """
    if type(vjp_recompute) is not bool:
        raise UnsupportedOperation("install: vjp_recompute must be a Boolean")
    for name, value in (("g_batch_gpu", g_batch_gpu), ("d_batch_gpu", d_batch_gpu)):
        if value is not None and (type(value) is not int or value < 1):
            raise UnsupportedOperation(f"install: {name} must be a positive integer or None")
    nets = (G, D)
    if not (type(_unwrap(G)) is NW.Generator and type(_unwrap(D)) is NW.Discriminator):
        raise UnsupportedOperation("install: a Generator and Discriminator are required in that order")
    for net in nets:
        inner = _unwrap(net)
        if not inner.MainLayers or any(not group.Layers for group in inner.MainLayers):
            raise UnsupportedOperation("install: every model must have nonempty FFN stages")
        if len(inner.TransitionLayers) != len(inner.MainLayers)-1:
            raise UnsupportedOperation("install: transition count must connect every adjacent FFN stage")
        if any(len(group.Layers) != len(group.ParametrizedAlphas) for group in inner.MainLayers):
            raise UnsupportedOperation("install: each FFN must have its original residual gain")
    dev = _device_of([_unwrap(n) for n in nets])
    blocks, res_, heads = training_requirements(G, D, g_batch_gpu, d_batch_gpu)
    specs = list(dict.fromkeys(blocks.values())) + res_ + heads
    for spec in specs:
        K._check_spec_static(spec, True)
    from R3GAN2.kernels.ops.normweight import validate_weight
    for net in nets:
        for module in _unwrap(net).modules():
            if isinstance(module, MPL.NormalizedWeight):
                validate_weight(module.Weight, device=dev)
            if isinstance(module, (RS.InterpolativeUpsampler, RS.InterpolativeDownsampler,
                                   RS.PolyphaseUpsampler, RS.PolyphaseDownsampler)):
                ratio = getattr(module, "ChannelRatio", 1)
                taps = 4 if ratio == 1 else 3
                f = module.Kernel
                if not (f.dtype is torch.float32 and f.device == dev and not f.requires_grad
                        and f.is_contiguous() and tuple(f.shape) == (taps, taps)):
                    raise UnsupportedOperation(f"install: resampler requires a fixed contiguous fp32 {taps}x{taps} filter")
        for group in _unwrap(net).MainLayers:
            for block, alpha in zip(group.Layers, group.ParametrizedAlphas):
                value = alpha.Value
                width = block.LinearLayer3.Weight.Weight.shape[0]
                if not (value.device == dev and value.dtype is torch.float32 and value.is_contiguous()
                        and value.numel() == width):
                    raise UnsupportedOperation("install: bounded residual gains require contiguous fp32 channel parameters")
    from R3GAN2.kernels.contract import validate_ffn_weights
    for block, spec in blocks.items():
        validate_ffn_weights(ffn_params(block, spec.boundary), device=dev)
    plan = _plan(nets, blocks, vjp_recompute)
    tx = _Transaction()
    settings = _precision_settings()
    previous = [(obj, name, getattr(obj, name)) for obj, name, _ in settings]
    old_ready = K.readiness(dev)
    try:
        for obj, name, value in settings:
            setattr(obj, name, value)
        candidate = K._prepare_readiness(dev, specs, training=True)
        bound, unchanged = _commit(plan, tx)
        K._publish_readiness(candidate)
        st = kernel_status(G, D)
        st.update(bound=bound, unchanged=unchanged, vjp_recompute=vjp_recompute,
                  g_batch_gpu=g_batch_gpu, d_batch_gpu=d_batch_gpu)
        return _readonly(st)
    except BaseException:
        tx.rollback()
        if old_ready is None:
            K._READY.pop(dev.index, None)
        else:
            K._READY[dev.index] = old_ready
        # Legacy setters also affect operator precision. Restore those first,
        # then the individual precision values, including inherited values.
        for obj, name, value in previous:
            setattr(obj, name, value)
        raise




def kernel_status(*nets) -> Dict[str, Any]:
    """Read-only: per model class the bound / base-method counts of every table method, the device and its
    readiness (api.kernel_readiness), and a one-paragraph summary.  Never binds, builds or launches."""
    counts: Dict[str, Dict[str, int]] = {}
    devs = set()
    installed_fns = set()
    policies = set()
    for net in nets:
        inner = _unwrap(net)
        for t in inner.parameters():
            devs.add(t.device)
            break
        for module in inner.modules():
            for b in _BY_TYPE.get(type(module), ()):
                key = f"{b.cls.__name__}.{b.name}"
                c = counts.setdefault(key, {"bound": 0, "base": 0})
                cur = module.__dict__.get(b.name)
                if isinstance(cur, Bound):
                    c["bound"] += 1
                    installed_fns.add(getattr(cur.fn, "__name__", str(cur.fn)))
                    if cur.fn is _ffn_forward:
                        policies.add(cur.data[1])
                else:
                    c["base"] += 1
    device = str(next(iter(devs))) if len(devs) == 1 else (None if not devs else sorted(str(d) for d in devs))
    ready = K.kernel_readiness(device) if isinstance(device, str) and device.startswith("cuda") else {"ready": False, "device": device}
    n_bound = sum(c["bound"] for c in counts.values())
    n_base = sum(c["base"] for c in counts.values())
    mode = "training" if "_ffn_forward" in installed_fns else "none"
    summary = (f"kernel bindings: {n_bound} bound / {n_base} base methods over {len(counts)} methods "
               f"({mode} install); device {device}: {'ready' if ready.get('ready') else 'NOT ready'}"
               + (f" ({ready.get('arch')}, cc {ready['cc'][0]}.{ready['cc'][1]}, {'training' if ready.get('training') else 'evaluation'} readiness, "
                  f"{len(ready.get('specs', []))} descriptors checked"
                  f"{'' if ready.get('hardware_verified', True) else ', NO hardware certification for this architecture'})" if ready.get("ready") else ""))
    return {"device": device, "ready": ready, "mode": mode,
            "vjp_recompute": next(iter(policies)) if len(policies) == 1 else tuple(sorted(policies)), "counts": counts, "bound": n_bound, "base": n_base, "summary": summary}
